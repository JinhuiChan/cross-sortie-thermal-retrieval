"""Score additional pinned checkpoints using the exact frozen evaluate_external.py pipeline."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True, help="Path to frozen evaluate_external.py")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--checkpoints-json", type=Path, required=True, help="JSON mapping arm_name -> {path, sha256, policy, epoch}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()

    eval_path = args.evaluator.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("_frozen_eval_external", eval_path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    project, output = args.project.resolve(), args.output.resolve()
    ev.require(project != output and project not in output.parents, "Place results outside frozen project")
    ev.require(not (output / "summary.json").exists(), "Choose a new output directory")

    queries, gallery, positives, evidence = ev.audit_manifest(args.manifest.resolve(), args.manifest_sha256)
    ckpt_spec = json.loads(args.checkpoints_json.read_text(encoding="utf-8"))
    resolved = {}
    for name, meta in ckpt_spec.items():
        p = Path(meta["path"]).resolve(strict=True)
        expected = meta["sha256"]
        ev.require(ev.valid_digest(expected) and ev.file_sha(p) == expected, f"Checkpoint SHA-256 mismatch: {name}")
        resolved[name] = (p, expected, meta)

    sys.dont_write_bytecode = True
    os.chdir(eval_path.parent)
    runtime = ev.load_frozen_runtime(project)
    torch = runtime[2].torch
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device)

    cohort = [{"query_id": image.id, "positive_gallery_indices": indices}
              for image, indices in zip(queries, positives)]
    summary = {
        **evidence,
        "scope": "Extended pinned checkpoint scoring via frozen evaluate_external.py pipeline",
        "evaluator_sha256": ev.file_sha(eval_path),
        "prefit_manifest_sha256": ev.PREFIT_SHA,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "gallery_ids": [image.id for image in gallery],
        "queries": cohort,
        "arms": {},
    }
    for arm, (checkpoint, checkpoint_sha, meta) in resolved.items():
        print(f"Encoding and scoring {arm} ({meta.get('policy')}, e{meta.get('epoch')}) on {device}", flush=True)
        q, g, repeat = ev.embed_arm(project, runtime, checkpoint, device, queries, gallery)
        ev.require(ev.file_sha(checkpoint) == checkpoint_sha, f"Checkpoint changed during scoring: {arm}")
        ranked, metrics, hit_counts = ev.score(q, g, positives)
        for row, query in zip(ranked, cohort):
            row.update(query)
        path = output / f"{arm}_rankings.json"
        ev.save_json(path, {"checkpoint_sha256": checkpoint_sha, "queries": ranked})
        summary["arms"][arm] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "policy": meta.get("policy"),
            "epoch": meta.get("epoch"),
            "metric_percent": metrics,
            "hit_counts": hit_counts,
            "repeated_query_check": repeat,
            "rankings": path.name,
            "rankings_sha256": ev.file_sha(path),
        }
        print(json.dumps({"arm": arm, **metrics}), flush=True)
    ev.save_json(output / "summary.json", summary)

if __name__ == "__main__":
    main()
