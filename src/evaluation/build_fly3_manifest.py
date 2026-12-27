"""Build SHA-256 pinned full-gallery manifest for unexposed FastSearch gs-fly3-ir."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path.home() / "红外光学跨模态"
FASTSEARCH = ROOT / "datasets/快搜/Search-Dataset-train"
FLY3 = FASTSEARCH / "gs-fly3-ir"
FLY2 = FASTSEARCH / "gs-fly2-ir"
SCOPE = ROOT / ".transfer_20261220/seed43_replication/project/source_exposure_control_20261024/scope.json"
OUT = Path(__file__).resolve().parent

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    f2_train_rows = list(csv.reader((FLY2 / "splits/train-19zl.csv").open(encoding="utf-8")))
    f2_train_sat_shas = {sha(FLY2 / r[0]) for r in f2_train_rows}
    f2_train_drone_shas = {sha(FLY2 / r[1]) for r in f2_train_rows}
    scope = json.loads(SCOPE.read_text(encoding="utf-8"))
    f1_exp_drone_shas = {sha(Path(p)) for p in scope["mapping"].values()}
    f1_exp_sat_shas = {sha(FLY2 / sat) for sat in scope["mapping"]}

    rows = list(csv.DictReader((FLY3 / "matches.csv").open(encoding="utf-8-sig")))
    by_sat = defaultdict(list)
    for r in rows:
        by_sat[r["satellite_name"]].append(r["drone_name"])

    drone_files = sorted(p.name for p in (FLY3 / "drone").iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    gallery = []
    gallery_shas = set()
    for name in drone_files:
        rel = f"drone/{name}"
        d = sha(FLY3 / rel)
        gallery_shas.add(d)
        gallery.append({"id": rel, "path": rel, "sha256": d})

    queries = []
    seen_ids, absent_ids, exp_anchor_ids = [], [], []
    for sat in sorted(by_sat):
        rel = f"satellite/{sat}"
        d = sha(FLY3 / rel)
        pos = sorted({f"drone/{g}" for g in by_sat[sat]})
        queries.append({"id": rel, "path": rel, "sha256": d, "positives": pos})
        if d in f2_train_sat_shas:
            seen_ids.append(rel)
        else:
            absent_ids.append(rel)
        if d in f1_exp_sat_shas:
            exp_anchor_ids.append(rel)

    manifest = {
        "dataset": "FastSearch/gs-fly3-ir",
        "revision": f"matches_csv_sha256:{sha(FLY3 / 'matches.csv')}",
        "data_root": str(FLY3.resolve()),
        "queries": queries,
        "gallery": gallery,
    }
    manifest_path = OUT / "manifest.json"
    manifest_bytes = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    audit = {
        "dataset": manifest["dataset"],
        "revision": manifest["revision"],
        "manifest_sha256": manifest_sha,
        "queries": len(queries),
        "gallery": len(gallery),
        "relevant_pairs": sum(len(q["positives"]) for q in queries),
        "queries_byte_seen_in_fly2_train": len(seen_ids),
        "queries_byte_absent_from_fly2_train": len(absent_ids),
        "queries_byte_seen_in_44_exposure_anchors": len(exp_anchor_ids),
        "gallery_drone_byte_overlap_fly2_train": len(gallery_shas & f2_train_drone_shas),
        "gallery_drone_byte_overlap_44_fly1_exposure": len(gallery_shas & f1_exp_drone_shas),
        "native_train_seen_query_ids": seen_ids,
        "native_train_absent_query_ids": absent_ids,
    }
    (OUT / "manifest_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if not isinstance(v, list)}, indent=2), flush=True)

if __name__ == "__main__":
    main()
