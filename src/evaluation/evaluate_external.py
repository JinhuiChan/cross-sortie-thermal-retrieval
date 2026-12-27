#!/usr/bin/env python3
"""Evaluate the fixed seed-43 epoch-40 FastSearch encoders on a labeled corpus."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile


ARMS = ("ordinary", "exposure", "mask")
SEED = 43
EPOCH = 40
SUMMARY_PATH = (
    "runs/seed43_mask_20261220T140228Z_y3TYbG/"
    "matched_postfit_environment_checked/summary.json"
)
SUMMARY_SHA = "d48d6fa98d1ad3052036e8d35e283e372799329a3b963991362c9589d39337c7"
SUMMARY_RELEASE_SHA = "205e2703648c7fd36b0385ac91a20a9fa38fb35f66a9ff919c8710664fe0f051"
ALLOWED_SUMMARY_SHAS = (SUMMARY_SHA, SUMMARY_RELEASE_SHA)
PREFIT_MANIFEST = "source_spatial_scope_20261028/final_consumed_manifest.json"
PREFIT_SHA = "876f6c1d92848ba4b30ba07f010b7a1cf4f35f2707ba3055b1076e5a9bdb2319"
BATCH = 8
RECALL_K = (1, 5, 10)


@dataclass(frozen=True)
class ImageRecord:
    id: str
    path: Path
    sha256: str


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pinned_json(path, expected=None):
    body = path.read_bytes()
    actual = hashlib.sha256(body).hexdigest()
    if expected is not None:
        allowed = (expected,) if isinstance(expected, str) else tuple(expected)
        require(actual in allowed, f"JSON SHA-256 mismatch: {path} (got {actual})")
    data = json.loads(body)
    require(isinstance(data, dict), f"Expected a JSON object: {path}")
    return data, actual


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def load_image_list(rows, role, root):
    require(isinstance(rows, list) and rows, f"Expected a nonempty {role} list")
    records, ids = [], set()
    for row in rows:
        require(isinstance(row, dict), f"Expected an object in {role}")
        identity, name, digest = row.get("id"), row.get("path"), row.get("sha256")
        require(nonempty_string(identity) and identity not in ids,
                f"Empty or repeated {role} ID: {identity!r}")
        require(nonempty_string(name) and "\\" not in name and ":" not in name,
                f"Expected a relative POSIX path for {role} {identity!r}")
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and ".." not in relative.parts and relative.parts,
                f"Invalid {role} path: {name}")
        path = root.joinpath(*relative.parts).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file(), f"Path outside data root: {name}")
        require(valid_digest(digest), f"Invalid SHA-256 for {role} {identity!r}")
        require(file_sha(path) == digest, f"SHA-256 mismatch for {role} {identity!r}: {name}")
        records.append(ImageRecord(identity, path, digest))
        ids.add(identity)
    return records


def audit_manifest(path, expected):
    manifest, digest = read_pinned_json(path, expected)
    for field in ("dataset", "revision", "data_root"):
        require(nonempty_string(manifest.get(field)), f"Expected a nonempty {field}")
    root = Path(manifest["data_root"])
    require(root.is_absolute(), "data_root must be absolute on the scoring host")
    root = root.resolve(strict=True)
    require(root.is_dir(), f"Expected data directory: {root}")

    queries = load_image_list(manifest.get("queries"), "queries", root)
    gallery = load_image_list(manifest.get("gallery"), "gallery", root)
    index = {image.id: i for i, image in enumerate(gallery)}
    positives = []
    for row in manifest["queries"]:
        ids = row.get("positives")
        require(isinstance(ids, list) and ids, f"No positives for {row['id']!r}")
        require(all(isinstance(item, str) and item in index for item in ids),
                f"Unresolved gallery positive for {row['id']!r}")
        require(len(ids) == len(set(ids)), f"Repeated positives for {row['id']!r}")
        positives.append([index[item] for item in ids])

    query_sha = {item.sha256 for item in queries}
    gallery_sha = {item.sha256 for item in gallery}
    audit = {
        "dataset": manifest["dataset"],
        "revision": manifest["revision"],
        "manifest_sha256": digest,
        "query_count": len(queries),
        "gallery_count": len(gallery),
        "labeled_query_gallery_pairs": sum(map(len, positives)),
        "unique_query_image_sha256": len(query_sha),
        "unique_gallery_image_sha256": len(gallery_sha),
        "shared_query_gallery_sha256": sorted(query_sha & gallery_sha),
    }
    return queries, gallery, positives, audit


def resolve_checkpoints(project, summary_path, random_path, random_digest):
    summary, actual_summary_sha = read_pinned_json(summary_path, ALLOWED_SUMMARY_SHAS)
    require(summary.get("seed") == SEED, "Incorrect frozen training seed")
    runs = (project / "runs").resolve()
    result = {}
    for arm in ARMS:
        training = summary["training"][arm]
        archived_run = PurePosixPath(training["run"])
        archived_key = str(archived_run / "artifacts" / f"weights_e{EPOCH}.pth")
        expected = training["archived_file_sha256"][archived_key]
        path = (runs / archived_run.name / "artifacts" / f"weights_e{EPOCH}.pth").resolve()
        require(path.is_relative_to(runs), f"Checkpoint outside runs root: {arm}")
        require(valid_digest(expected) and file_sha(path) == expected,
                f"Epoch-{EPOCH} checkpoint SHA-256 mismatch: {arm}")
        result[arm] = (path, expected)
    if random_path is not None:
        require(file_sha(random_path) == random_digest, "Random checkpoint SHA-256 mismatch")
        result["random"] = (random_path, random_digest)
    return result, actual_summary_sha


def import_pinned(project, relative, manifest, module_name):
    path = project / relative
    require(file_sha(path) == manifest.get(str(path)), f"Unfrozen import: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_frozen_runtime(project):
    manifest_path = project / PREFIT_MANIFEST
    manifest, _ = read_pinned_json(manifest_path, PREFIT_SHA)
    retention = import_pinned(project, "native_retention_20261024/fly1_eval.py",
                              manifest, "_external_frozen_retention")
    manifest, watches = retention.load_preflight(manifest_path.parent)
    protocol = import_pinned(project, "source_exposure_fly1_validation_20261024/protocol.py",
                             manifest, "_external_frozen_protocol")
    helper = retention.load_source_helper(project, manifest)
    train, factory = helper.load_runtime(project, manifest)
    return helper, protocol, train, factory, manifest, watches


def setup_transform(train, cv2):
    return train.A.Compose([
        train.A.Resize(384, 384, interpolation=cv2.INTER_LINEAR_EXACT, p=1),
        train.A.Normalize(train.MEAN, train.STD),
        train.ToTensorV2(),
    ])


def decode_image(record, torch, transform, cv2, np):
    image_bytes = record.path.read_bytes()
    require(hashlib.sha256(image_bytes).hexdigest() == record.sha256,
            f"Image changed after manifest audit: {record.id}")
    bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None, f"OpenCV could not decode image: {record.id}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = transform(image=rgb)["image"]
    require(tensor.shape == (3, 384, 384) and tensor.dtype == torch.float32
            and torch.isfinite(tensor).all(), f"Invalid normalized image: {record.id}")
    return tensor


def embed_arm(project, runtime, checkpoint, device, queries, gallery):
    import cv2
    import numpy as np

    helper, protocol, train, factory, manifest, watches = runtime
    torch = train.torch
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and bool(state) and all(torch.is_tensor(v) for v in state.values())
            and all(torch.isfinite(v).all() for v in state.values() if torch.is_floating_point(v)),
            "Invalid checkpoint tensors")
    model = helper.construct_model(train, factory, device, state)
    model.eval()
    model.zero_grad(set_to_none=True)

    def check_state():
        current = model.state_dict()
        require(set(current) == set(state) and all(torch.equal(v.detach().cpu(), state[key])
                                                   for key, v in current.items()),
                "Checkpoint/model state tensors differ")

    def forward(images, indices, view):
        tensors = {i: decode_image(images[i], torch, transform, cv2, np)
                   for i in dict.fromkeys(indices)}
        batch = torch.stack([tensors[i] for i in indices]).to(device)
        values = model(batch, view=view)[-2].detach().cpu().numpy().copy()
        require(values.shape == (BATCH, 1024) and values.dtype == np.float32
                and np.isfinite(values).all(), f"Invalid {view} GAP descriptors")
        return values

    check_state()
    transform = setup_transform(train, cv2)
    features = {}
    with torch.no_grad():
        for view, images in (("sat", queries), ("drone", gallery)):
            values = []
            for real, padded in protocol.batches(len(images)):
                encoded = forward(images, padded, view)
                if view == "sat" and not values:
                    first_query_batch, first_query_features = padded, encoded
                values.append(encoded[:len(real)])
            features[view] = np.concatenate(values)
        repeat = helper.check_repeat(first_query_features, forward(queries, first_query_batch, "sat"))
    check_state()
    require(not model.training and all(p.grad is None for p in model.parameters()),
            "Forward changed eval mode or produced model gradients")
    helper.project_sources(project, manifest)
    require(all(file_sha(Path(path)) == digest for path, digest in watches.items()),
            "Frozen preflight files changed during scoring")
    return features["sat"], features["drone"], repeat


def score(query, gallery, positives):
    import numpy as np

    query, gallery = (np.asarray(value, dtype=np.float64) for value in (query, gallery))
    require(query.ndim == gallery.ndim == 2 and query.size and gallery.size
            and query.shape[1] == gallery.shape[1] and len(query) == len(positives),
            "Incompatible descriptor/positive layouts")

    def normalize(values):
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        require(np.isfinite(values).all() and np.isfinite(norms).all() and (norms > 0).all(),
                "Descriptors must be finite and nonzero")
        return values / norms

    query, gallery = normalize(query), normalize(gallery)
    results, hits = [], {k: 0 for k in RECALL_K}
    for start in range(0, len(query), 128):
        cosine = query[start:start + 128] @ gallery.T
        orders = np.argsort(-cosine, axis=1, kind="stable")
        for order, relevant in zip(orders, positives[start:start + len(orders)]):
            ranks = np.flatnonzero(np.isin(order, relevant)) + 1
            require(len(ranks) == len(relevant) and len(ranks), "Invalid positive gallery indices")
            ap = np.mean(np.arange(1, len(ranks) + 1, dtype=np.float64) / ranks)
            query_hits = {f"R@{k}_hit": bool(ranks[0] <= k) for k in RECALL_K}
            for k in RECALL_K:
                hits[k] += query_hits[f"R@{k}_hit"]
            results.append({
                "AP": float(ap),
                "positive_ranks": ranks.tolist(),
                "gallery_rank_order": order.tolist(),
                **query_hits,
            })
    metrics = {"mAP": float(100 * np.mean([row["AP"] for row in results]))}
    metrics.update({f"R@{k}": 100 * count / len(results) for k, count in hits.items()})
    return results, metrics, {f"R@{k}": count for k, count in hits.items()}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                                     prefix=f".{path.name}.", suffix=".tmp", dir=path.parent) as out:
        pending = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            out.write("\n")
        except BaseException:
            out.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Frozen cross_modal_retrieval root")
    parser.add_argument("--manifest", type=Path, required=True, help="Labeled corpus manifest")
    parser.add_argument("--manifest-sha256", help="Pin the raw manifest JSON bytes")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for metrics and rankings")
    parser.add_argument("--summary", type=Path, help="Relocated seed43 summary with the exact archived SHA")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--audit-only", action="store_true", help="Verify images and labels without encoding")
    parser.add_argument("--random-checkpoint", type=Path, help="Optional explicit random-mask control weights")
    parser.add_argument("--random-sha256", help="Expected SHA-256 of the optional random-mask weights")
    args = parser.parse_args()

    if args.manifest_sha256 is not None and not valid_digest(args.manifest_sha256):
        parser.error("--manifest-sha256 needs a lowercase SHA-256 digest")
    if args.random_checkpoint is not None or args.random_sha256 is not None:
        if args.random_checkpoint is None or not valid_digest(args.random_sha256):
            parser.error("--random-checkpoint and --random-sha256 must be supplied together")
    project, output = args.project.resolve(), args.output.resolve()
    queries, gallery, positives, evidence = audit_manifest(args.manifest.resolve(), args.manifest_sha256)
    if args.audit_only:
        save_json(output / "input_audit.json", {"status": "passed", **evidence})
        print(f"Verified {len(queries)} queries, {len(gallery)} gallery images and "
              f"{evidence['labeled_query_gallery_pairs']} labeled pairs", flush=True)
        return

    script = Path(__file__).resolve()
    require(project not in script.parents, "Place the scoring adapter outside the frozen project tree")
    require(project != output and project not in output.parents,
            "Place external results outside the frozen project tree")
    require(not (output / "summary.json").exists(), "Choose a new output directory for a new run")
    summary = args.summary.resolve() if args.summary else project / SUMMARY_PATH
    random = args.random_checkpoint.resolve() if args.random_checkpoint else None
    checkpoints, input_summary_sha = resolve_checkpoints(project, summary, random, args.random_sha256)
    sys.dont_write_bytecode = True
    os.chdir(script.parent)  # Frozen import scanner resolves relative synthetic torch module paths.
    runtime = load_frozen_runtime(project)
    torch = runtime[2].torch
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device)

    cohort = [{"query_id": image.id, "positive_gallery_indices": indices}
              for image, indices in zip(queries, positives)]
    summary = {
        **evidence,
        "scope": "External corpus transfer of frozen seed-43 FastSearch epoch-40 checkpoints",
        "geographic_isolation_established": False,
        "training_seed": SEED,
        "checkpoint_epoch": EPOCH,
        "input_summary_sha256": input_summary_sha,
        "archived_seed43_summary_sha256": SUMMARY_SHA,
        "prefit_manifest_sha256": PREFIT_SHA,
        "evaluation_source_sha256": file_sha(script),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "preprocessing": "OpenCV IMREAD_COLOR, BGR to RGB, original 384 LINEAR_EXACT and training normalization",
        "descriptors": "Frozen GAP-1024; query view sat, gallery view drone; batch 8",
        "ranking": "Float64 cosine against complete gallery, stable ties in manifest gallery order",
        "metric_units": "Aggregate mAP and R@k are percentages, per-query AP is a fraction",
        "gallery_rank_encoding": "Each order lists zero-based indices of gallery_ids from best to worst",
        "gallery_ids": [image.id for image in gallery],
        "queries": cohort,
        "arms": {},
    }

    for arm, (checkpoint, checkpoint_sha) in checkpoints.items():
        print(f"Encoding and scoring {arm} on {device}", flush=True)
        q, g, repeat = embed_arm(project, runtime, checkpoint, device, queries, gallery)
        require(file_sha(checkpoint) == checkpoint_sha, f"Checkpoint changed during scoring: {arm}")
        ranked, metrics, hit_counts = score(q, g, positives)
        for row, query in zip(ranked, cohort):
            row.update(query)
        path = output / f"{arm}_rankings.json"
        save_json(path, {"checkpoint_sha256": checkpoint_sha, "queries": ranked})
        summary["arms"][arm] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "metric_percent": metrics,
            "hit_counts": hit_counts,
            "repeated_query_check": repeat,
            "rankings": path.name,
            "rankings_sha256": file_sha(path),
        }
        print(json.dumps({"arm": arm, **metrics}), flush=True)
    save_json(output / "summary.json", summary)


if __name__ == "__main__":
    main()

