"""Build the frozen full-gallery IR-VL328 manifest, with optional FastSearch byte audit."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "happyPHD/IR-VL328"
REVISION = "41c6011d678c8acd1d592dc1f63c148cd8a24ca5"
EXPECTED_QUERIES = {f"{index:04d}" for index in range(200, 328)}
IMAGE = re.compile(r"test/(query_satellite|gallery_drone)/(\d{4})/([^/]+\.(?:jpe?g|png|bmp|tiff?))", re.I)


def digest(path):
    with path.open("rb") as f:
        value = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--official-files", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--manifest-data-root", help="If different, absolute path on the scoring host")
    parser.add_argument("--fastsearch", type=Path, help="Search-Dataset-train path with gs-fly1/2-ir")
    args = parser.parse_args()

    data = args.data.resolve(strict=True)
    official = json.loads(args.official_files.read_text(encoding="utf8"))
    if (official.get("dataset"), official.get("revision"), official.get("license")) != (DATASET, REVISION, "apache-2.0"):
        raise ValueError("Unexpected official repository identity")

    roles = defaultdict(lambda: defaultdict(list))
    by_sha = defaultdict(list)
    entries = official["files"]
    for name, metadata in sorted(entries.items()):
        if name == "README.md":
            continue
        match = IMAGE.fullmatch(name)
        if not match:
            raise ValueError(f"Unexpected external file {name}")
        role, scene, leaf = match.groups()
        path = (data / name).resolve(strict=True)
        if not path.is_relative_to(data) or not path.is_file():
            raise ValueError(f"External path is not a safe regular file: {name}")
        if metadata.get("bytes") is not None and path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Official length differs for {name}")
        image_sha = digest(path)
        expected_sha = metadata.get("source_lfs_sha256")
        if expected_sha and expected_sha != image_sha:
            raise ValueError(f"Official LFS digest differs for {name}")
        record = {"id": f"{scene}/{leaf}" if role == "gallery_drone" else scene,
                  "path": name, "sha256": image_sha}
        roles[role][scene].append(record)
        by_sha[image_sha].append(name)

    gallery_groups = roles["gallery_drone"]
    query_groups = roles["query_satellite"]
    if set(query_groups) != EXPECTED_QUERIES or set(map(len, query_groups.values())) != {1}:
        raise ValueError("Unexpected official satellite query groups")
    if len(gallery_groups) != 336 or set(map(len, gallery_groups.values())) != {55} or not set(query_groups) <= set(gallery_groups):
        raise ValueError("Unexpected full gallery or incomplete 55-view relevance class")
    gallery = [record for label in sorted(gallery_groups) for record in gallery_groups[label]]
    queries = [dict(query_groups[label][0], positives=[record["id"] for record in gallery_groups[label]])
               for label in sorted(query_groups)]

    data_root = args.manifest_data_root or str(data)
    if not Path(data_root).is_absolute() and not data_root.startswith("/"):
        raise ValueError("Scoring host data root must be absolute")
    overlapping_files = []
    fastsearch_counts = Counter()
    if args.fastsearch:
        root = args.fastsearch.resolve(strict=True)
        for flight in ("gs-fly1-ir", "gs-fly2-ir"):
            for role in ("drone", "satellite"):
                source = root / flight / role
                paths = sorted(path for path in source.glob("*") if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"))
                if not paths:
                    raise ValueError(f"No FastSearch source files under {source}")
                fastsearch_counts[f"{flight}/{role}"] = len(paths)
                for path in paths:
                    external = by_sha.get(digest(path))
                    if external:
                        overlapping_files.append({"fastsearch": path.relative_to(root).as_posix(), "irvl328": external})
        if overlapping_files:
            save_json(args.audit, {"status": "overlap_requires_review", "byte_matches": overlapping_files})
            raise ValueError(f"Found {len(overlapping_files)} exact FastSearch/IR-VL328 file overlaps; review before scoring")

    save_json(args.output, {"dataset": DATASET, "revision": REVISION, "data_root": data_root,
                           "queries": queries, "gallery": gallery})
    save_json(args.audit, {"status": "manifest_created", "dataset": DATASET, "revision": REVISION,
                          "manifest_sha256": digest(args.output), "official_files_sha256": digest(args.official_files),
                          "queries": len(queries), "gallery": len(gallery), "gallery_locations": len(gallery_groups),
                          "gallery_locations_without_query": len(gallery_groups) - len(queries),
                          "relevant_pairs": sum(len(record["positives"]) for record in queries),
                          "query_duplicate_bytes": len(queries) - len({record["sha256"] for record in queries}),
                          "gallery_duplicate_bytes": len(gallery) - len({record["sha256"] for record in gallery}),
                          "shared_query_gallery_sha256": sorted({record["sha256"] for record in gallery} &
                                                                 {record["sha256"] for record in queries}),
                          "fastsearch_counts": fastsearch_counts, "fastsearch_exact_byte_matches": overlapping_files})
    print(f"{len(queries)} queries, {len(gallery)} gallery images; {digest(args.output)}", flush=True)


if __name__ == "__main__":
    main()