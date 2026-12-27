"""Postfit, candidate-only scoring for the fixed seed-42 spatial DSA control."""

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


MANIFEST_SHA = "876f6c1d92848ba4b30ba07f010b7a1cf4f35f2707ba3055b1076e5a9bdb2319"
ARCHIVED_FLY2 = {
    "P": ("fda_pair_20261020/evaluation.json", "runs/FDA_PAIR_fly2_s42_20261020"),
    "E": ("source_exposure_control_20261024/evaluation.json", "runs/SOURCE_EXPOSURE_fly2_s42_20261024"),
}
FROZEN_EVAL_SOURCES = (
    "prep/eval_branch_results.py",
    "prep/eval_common.py",
    "prep/export_spatial_rankings.py",
    "prep/reeval_dac.py",
    "prep/strong_dac_repeat.py",
    "native_retention_20261024/protocol.py",
)


def file_sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def bind_file(manifest, canonical_path, source_path=None):
    source_path = source_path or canonical_path
    expected = manifest.get(str(canonical_path))
    require(expected is not None, f"No archived hash for {canonical_path}")
    actual = file_sha256(source_path)
    require(actual == expected, f"Bytes differ from archived hash: {source_path}")
    return actual


def build_fly2_protocol(data, manifest):
    split = data / "splits/val-19zl.csv"
    bind_file(manifest, split)
    gallery = sorted(p.name for p in (data / "drone").glob("*.jpg"))
    indices = {f"drone/{name}": i for i, name in enumerate(gallery)}
    grouped = {}
    with split.open(newline="", encoding="utf-8") as stream:
        for sat, drone, _ in csv.reader(stream):
            require(re.fullmatch(r"satellite/[0-9]{6}\.jpg", sat), f"Invalid query path {sat}")
            grouped.setdefault(sat, set()).add(indices[drone])
    queries = list(grouped)
    positives = [sorted(grouped[name]) for name in queries]
    require((len(queries), len(gallery), sum(map(len, positives))) == (33, 850, 69),
            "Historic FLY2 protocol counts changed")
    for image in [data / name for name in queries] + [data / "drone" / name for name in gallery]:
        bind_file(manifest, image)
    return {"queries": queries, "gallery": gallery, "positive_indices": positives}


def recompute_fly2(report, expected, prefix):
    require(all(report[key] == value for key, value in expected.items()),
            "FLY2 query/gallery order or positives differ from the archived protocol")
    results = {}
    gallery_ids = set(range(len(expected["gallery"])))
    for tag in ("best", "e40"):
        item = report["checkpoints"][f"{prefix}/weights_{tag}.pth"]
        rows = item["full_order"]
        positives = [set(row) for row in expected["positive_indices"]]
        require(len(rows) == len(item["ap"]) == len(positives), "Incomplete FLY2 rankings")
        for row in rows:
            require(len(row) == len(gallery_ids) and all(type(i) is int for i in row)
                    and set(row) == gallery_ids, "A FLY2 ranking is not a complete permutation")
        aps = []
        for order, pos in zip(rows, positives):
            ranks = [i for i, index in enumerate(order, 1) if index in pos]
            aps.append(sum(hit / rank for hit, rank in enumerate(ranks, 1)) / len(pos))
        require(all(math.isclose(a, b, abs_tol=2e-7) for a, b in zip(aps, item["ap"])),
                "Stored per-query AP fails full-order recomputation")
        metrics = {"mAP": 100 * sum(aps) / len(aps)}
        for k in (1, 5, 10):
            metrics[f"R@{k}"] = 100 * sum(bool(set(row[:k]) & pos)
                                        for row, pos in zip(rows, positives)) / len(rows)
        saved = item["metrics"]
        for key, value in metrics.items():
            require(math.isclose(value, saved[key], rel_tol=0, abs_tol=2e-5),
                    f"Stored FLY2 {tag}/{key} fails full-order recomputation")
        # Use the archived evaluator's metric precision for threshold comparisons.
        results[tag] = {key: saved[key] for key in metrics}
    return results


def check_training(run, evaluator):
    artifacts = run / "artifacts"
    expected = dict(complete=True, calls=1520, removed=901, denominator=8,
                    extra_encoder_forwards=0, new_parameters=0, automatic_retry=False)
    receipt = artifacts / "spatial_receipt.json"
    require(evaluator.read_json(receipt) == expected, "Spatial control did not complete 40 epochs")
    with (artifacts / "finite_calls.jsonl").open(encoding="utf-8") as stream:
        finite = [json.loads(line) for line in stream]
    require(len(finite) == 1520 and all(
        record.get("call") == i and record.get("finite_before_clip") is True
        and math.isfinite(record["loss"]) and record.get("gradient_tensors", 0) > 0
        for i, record in enumerate(finite, 1)), "Incomplete or nonfinite training gradient evidence")
    with (run / "training.log").open(encoding="utf-8") as stream:
        log = stream.read()
    require(re.search(r"\[CFG\].*\bseed=42(?:\s|$)", log), "Run has no seed-42 configuration")
    require("[epoch 40/40]" in log, "Run log has no epoch-40 completion")
    checkpoints = {f"weights_e{i}.pth" for i in range(5, 41, 5)} | {"weights_best.pth"}
    require({p.name for p in artifacts.glob("*.pth")} == checkpoints,
            "Expected all eight periodic checkpoints and the own-best checkpoint")
    return artifacts


def score_fly2(project, data, manifest, artifacts, output, evaluator, reference_files, reuse_ranks=None):
    expected = build_fly2_protocol(data, manifest)
    cached = {}
    provenance = {}
    for tag, (path, prefix) in ARCHIVED_FLY2.items():
        canonical = project / path
        source = reference_files[tag] or canonical
        provenance[tag] = {"path": str(source), "sha256": bind_file(manifest, canonical, source)}
        cached[tag] = recompute_fly2(evaluator.read_json(source), expected, prefix)
    prefix = artifacts.relative_to(project).as_posix()
    ranks = output / "fly2_rankings.json"
    if reuse_ranks is None:
        with (output / "fly2_inference.log").open("x", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-B", "prep/eval_branch_results.py",
                            "--flight-dir", str(data), "--out", str(ranks), "--dirs", prefix],
                           cwd=project, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    else:
        shutil.copyfile(reuse_ranks, ranks)
        provenance["candidate_rankings_reused"] = {
            "path": str(reuse_ranks), "sha256": file_sha256(ranks),
        }
    report = evaluator.read_json(ranks)
    candidate = recompute_fly2(report, expected, prefix)
    for tag in ("best", "e40"):
        name = f"weights_{tag}.pth"
        require(report["checkpoints"][f"{prefix}/{name}"]["sha256"] == file_sha256(artifacts / name),
                f"Checkpoint bytes differ from FLY2 rank output: {name}")
    return candidate, cached, provenance


def score_fly1(project, manifest, checkpoint, reference, protocol, evaluator, output, deadline):
    helper = evaluator.load_source_helper(project, manifest)
    train, factory = helper.load_runtime(project, manifest)
    torch = train.torch
    torch.set_num_threads(4)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    require(bool(state) and all(torch.isfinite(v).all() for v in state.values()
                                if torch.is_floating_point(v)), "Nonfinite FLY1 candidate checkpoint")
    model = helper.construct_model(train, factory, device, state)
    current = model.state_dict()
    require(set(current) == set(state) and all(torch.equal(v.detach().cpu(), state[key])
                                               for key, v in current.items()),
            "Strict FLY1 candidate checkpoint tensor comparison failed")
    del current, state

    import cv2
    import numpy as np
    from PIL import Image

    transform = train.A.Compose([train.A.Resize(384, 384, interpolation=cv2.INTER_LINEAR_EXACT, p=1),
                                 train.A.Normalize(train.MEAN, train.STD), train.ToTensorV2()])
    images = {(r["role"], r["index"]): r for r in reference["frozen"]["images"]}
    accepted = {(r["role"], r["index"]): r for r in reference["input_records"]}
    require(len(images) == len(accepted) == 2028, "Incomplete FLY1 source or accepted input metadata")
    records = {}

    def read(role, indices):
        tensors = []
        for i in indices:
            deadline()
            key = (role, i)
            tensor, record = evaluator.preprocess_image(images[key], accepted[key], transform, cv2, Image)
            if key in records:
                evaluator.compare_saved(records[key], record, "Repeated/padded FLY1 input")
            records[key] = record
            tensors.append(tensor)
        return torch.stack(tensors)

    features, guards, counts = evaluator.encode_one(model, torch, device, read, protocol,
                                                    helper.check_repeat, deadline)
    ordered = [records[(role, i)] for role, n in (("query", 54), ("gallery", 1974)) for i in range(n)]
    evaluator.compare_saved(reference["input_records"], ordered, "Candidate/archived FLY1 input bytes")
    helper.project_sources(project, manifest)
    frozen = reference["frozen"]["protocol"]
    result = protocol.evaluate(features["q"], features["g"], frozen["positive_indices"], frozen["groups"])
    result.update(guards=guards, **counts, checkpoint_sha256=file_sha256(checkpoint))
    np.savez(output / "fly1_candidate_features.npz", **features)
    evaluator.save_json(output / "fly1_candidate_rankings.json", result)
    evaluator.save_json(output / "fly1_candidate_inputs.json", ordered)
    return {key: group["metrics"] for key, group in result["groups"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Remote cross_modal_retrieval directory")
    parser.add_argument("--run", type=Path, required=True, help="Run wrapper directory holding training.log and artifacts")
    parser.add_argument("--output", type=Path, help="New directory for evaluation; default RUN/postfit")
    parser.add_argument("--fly1-cache", type=Path, help="Exact hash-pinned FLY1 cache bundle directory, if relocated")
    parser.add_argument("--fly2-ordinary", type=Path, help="Exact relocated FLY2 FDA JSON, if necessary")
    parser.add_argument("--fly2-exposure", type=Path, help="Exact relocated FLY2 Exposure JSON, if necessary")
    parser.add_argument("--reuse-fly2-ranking", type=Path,
                        help="Previously encoded FLY2 rankings for the same two checkpoints")
    args = parser.parse_args()
    project, run = args.project.resolve(), args.run.resolve()
    output = (args.output or run / "postfit").resolve()
    require(project / "runs" in run.parents, "Expected a run under the project's runs directory")
    require(project not in Path(__file__).resolve().parents, "Run this adapter from outside the frozen project")
    sys.dont_write_bytecode = True
    os.environ.update(NO_ALBUMENTATIONS_UPDATE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TIMM_CHECK_FOR_UPDATES="0", PYTHONDONTWRITEBYTECODE="1")
    # Torch registries expose synthetic relative __file__ values. Keep their
    # resolution outside the project while the archived source scanner runs.
    os.chdir(Path(__file__).resolve().parent)
    study = project / "source_spatial_scope_20261028"
    archived = project / "native_retention_20261024/fly1_eval.py"
    manifest_path = study / "final_consumed_manifest.json"
    require(file_sha256(manifest_path) == MANIFEST_SHA, "Archived prefit manifest changed")
    bind_file(json.loads(manifest_path.read_text(encoding="utf-8")), archived)
    evaluator = load_module(archived, "_scope42_postfit_fly1")
    manifest, prefit_watches = evaluator.load_preflight(study)
    data = project.parent / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
    for name in FROZEN_EVAL_SOURCES:
        bind_file(manifest, project / name)
    artifacts = check_training(run, evaluator)
    payload = load_module(project / "prep/strong_dac_repeat.py", "_scope42_postfit_payload").payload_digest
    best = payload(artifacts / "weights_best.pth")
    matches = [i for i in range(5, 41, 5) if payload(artifacts / f"weights_e{i}.pth") == best]
    require(bool(matches), "Own-best payload matches no scheduled periodic checkpoint")

    cache = args.fly1_cache or project / "source_exposure_fly1_validation_20261024"
    reference = evaluator.authenticate_reference(cache)
    protocol_path = project / "source_exposure_fly1_validation_20261024/protocol.py"
    bind_file(manifest, protocol_path)
    protocol = evaluator.load_protocol(protocol_path)
    old_fly1 = evaluator.reference_results(reference, protocol)
    old_metrics = {tag: {k: v["metrics"] for k, v in item["groups"].items()}
                   for tag, item in old_fly1.items()}
    output.mkdir()
    candidate, fly2_refs, provenance = score_fly2(
        project, data, manifest, artifacts, output, evaluator,
        {"P": args.fly2_ordinary, "E": args.fly2_exposure}, reuse_ranks=args.reuse_fly2_ranking)
    fly1 = score_fly1(project, manifest, artifacts / "weights_e40.pth", reference, protocol,
                      evaluator, output, evaluator.Deadline())
    gate = load_module(project / "native_retention_20261024/protocol.py", "_scope42_postfit_gate")
    thresholds_met = gate.joint_gate(candidate, fly2_refs["P"], fly1, old_metrics["E"])
    evaluator.verify_files(prefit_watches)
    summary = {
        "scope": "postfit_development_check",
        "seed": 42,
        "candidate_run": str(run),
        "candidate_fly2": candidate,
        "archived_fly2": fly2_refs,
        "candidate_fly1_e40": fly1,
        "archived_fly1_e40": old_metrics,
        "best_matching_epochs": matches,
        "archived_fly2_provenance": provenance,
        "archived_fly1_provenance": reference["authenticated_files"],
        "artifacts": {f.name: file_sha256(f) for f in output.iterdir() if f.is_file()},
        "development_thresholds_met": thresholds_met,
        "historical_controller_completed": False,
        "full_original_closure_sha_validation": False,
        "independent_final_test": False,
        "new_algorithm_proven": False,
    }
    evaluator.save_json(output / "summary.json", summary)
    print("FLY2 candidate:", candidate, flush=True)
    print("FLY1 candidate at e40:", fly1, flush=True)
    print("Development thresholds met:", thresholds_met, flush=True)


if __name__ == "__main__":
    main()
