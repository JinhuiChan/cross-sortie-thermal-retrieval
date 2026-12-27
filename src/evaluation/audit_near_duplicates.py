"""Screen a locked external retrieval gallery for perceptual overlap with FastSearch."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

DISTANCE = 4
# At distance <= 4, at least one of five nonoverlapping bands must match.
BANDS = (13, 13, 13, 12, 12)
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def perceptual_hash(path):
    pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"Could not decode: {path}")
    reduced = cv2.resize(pixels, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(reduced)[:8, :8].ravel()[1:]
    median = np.median(coefficients)
    value = 0
    for above in coefficients > median:
        value = (value << 1) | int(above)
    return value


def band_keys(value):
    for number, width in enumerate(BANDS):
        yield number, value & ((1 << width) - 1)
        value >>= width


def collect_external(root, records):
    paths = []
    for row in records:
        path = (root / row["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Unsafe external image path {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"External bytes changed after manifest: {row['path']}")
        paths.append(path)
    return paths


def candidates(external_root, external, native_root, native, pool):
    by_band = defaultdict(list)
    native_hashes = list(pool.map(perceptual_hash, native))
    for index, value in enumerate(native_hashes):
        for band in band_keys(value):
            by_band[band].append(index)

    matches = []
    for path, value in zip(external, pool.map(perceptual_hash, external)):
        possible_indices = {index for band in band_keys(value) for index in by_band.get(band, ())}
        count = 0
        closest = []
        for index in sorted(possible_indices):
            distance = (value ^ native_hashes[index]).bit_count()
            if distance <= DISTANCE:
                count += 1
                closest.append((distance, index))
        if count:
            matches.append({
                "external": path.relative_to(external_root).as_posix(),
                "candidates": count,
                "closest": [{"hamming": distance, "fastsearch": native[index].relative_to(native_root).as_posix()}
                            for distance, index in sorted(closest)[:5]],
            })
    return {
        "external_images": len(external), "fastsearch_images": len(native),
        "external_images_with_candidates": len(matches),
        "candidate_pairs": sum(record["candidates"] for record in matches),
        "matches": matches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--fastsearch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.manifest_sha256:
        raise ValueError("External manifest digest differs")
    manifest = json.loads(raw)
    external_root = Path(manifest["data_root"]).resolve(strict=True)
    native_root = args.fastsearch.resolve(strict=True)
    cv2.setNumThreads(1)
    comparisons = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for field, native_role in (("queries", "satellite"), ("gallery", "drone")):
            external = collect_external(external_root, manifest[field])
            native = []
            for flight in ("gs-fly1-ir", "gs-fly2-ir"):
                folder = native_root / flight / native_role
                flight_paths = sorted(path for path in folder.iterdir()
                                      if path.is_file() and path.suffix.lower() in SUFFIXES)
                if not flight_paths:
                    raise ValueError(f"No FastSearch images under {folder}")
                native.extend(flight_paths)
            comparisons[field] = candidates(external_root, external, native_root, native, pool)

    result = {"manifest_sha256": args.manifest_sha256, "opencv": cv2.__version__,
              "method": "63 low-frequency grayscale DCT bits; median threshold after removing DC",
              "hamming_threshold": DISTANCE, "comparisons": comparisons}
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    for role, summary in comparisons.items():
        print(role, summary["external_images"], summary["fastsearch_images"], summary["candidate_pairs"])


if __name__ == "__main__":
    main()
