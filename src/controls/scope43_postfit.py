"""Matched seed-43 development evaluation of ordinary FDA, exposure, and DSA masking."""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import scope42_postfit as shared


ARMS = ("ordinary", "exposure", "mask")
STEPS = 1520
REMOVED = 884
P43_SHA = "3ec834ead907b22152158ed2e1961116a4af7dc93f00ac9c0cc23f8e89055ef7"
METRICS = ("mAP", "R@1", "R@5", "R@10")
FLY1_GROUPS = ("all", "native_train_absent")
NATIVE_RECORD_FIELDS = (
    "row", "satellite", "ir", "cell", "active", "source_sha256", "donor_sha256", "output_sha256",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expect_fields(record, fields, label):
    for key, expected in fields.items():
        value = record.get(key)
        require(type(value) is type(expected) and value == expected, f"{label}: invalid {key}")


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        values = [json.loads(line) for line in stream]
    require(len(values) == STEPS, f"Expected {STEPS} records in {path}")
    return values


def cfg_from_run(run, arm):
    with (run / "training.log").open(encoding="utf-8") as stream:
        log = stream.read()
    pattern = r"\[epoch (\d+)/40\]"
    configs = [line for line in log.splitlines() if line.startswith("[CFG]")]
    require(len(configs) == 1, f"{arm}: training log does not contain one CFG record")
    config = dict(re.findall(r"(\w+)=([^\s]+)", configs[0]))
    require(config.get("seed") == "43", f"{arm}: training log is not seed 43")
    config.pop("out", None)
    require([int(i) for i in re.findall(pattern, log)] == list(range(1, 41)),
            f"{arm}: incomplete 40-epoch log")
    require("DONE best_sat2drone_mAP=" in log, f"{arm}: missing successful training exit marker")
    return config


def completed_fit(run, arm, archived, active_images, payload):
    artifacts = run / "artifacts"
    receipt = artifacts / "fda_receipt.json"
    expect_fields(archived.read_json(receipt), {
        "complete": True, "epochs": 40, "batch_calls": STEPS, "finite_calls": STEPS,
        "active_images": active_images, "new_parameters": 0, "extra_encoder_forwards": 0,
        "beta": .01, "deterministic_private_schedule": True,
    }, f"{arm} FDA")
    finite_path = artifacts / "finite_calls.jsonl"
    for i, value in enumerate(jsonl(finite_path), 1):
        expect_fields(value, {"call": i, "finite_before_clip": True, "gradient_tensors": 371},
                      f"{arm} finite check {i}")
        require(type(value["loss"]) in (float, int) and math.isfinite(value["loss"]),
                f"{arm}: nonfinite loss at {i}")
    paths = [receipt, finite_path, artifacts / "fda_batches.jsonl", run / "training.log"]
    if arm == "ordinary":
        require(not (artifacts / "source_receipt.json").exists(), "Ordinary arm used source exposure")
    if arm != "mask":
        require(not (artifacts / "spatial_receipt.json").exists(), f"{arm} arm used the spatial mask")
    if arm in ("exposure", "mask"):
        source = artifacts / "source_receipt.json"
        expect_fields(archived.read_json(source), {
            "complete": True, "epochs": 40, "batch_calls": STEPS,
            "expected_replacements": REMOVED, "replacements": REMOVED,
            "native_events": STEPS * 8, "no_extra_neural_forwards": True,
            "native_FDA_donor_preserved": True, "native_input_matches_checked_before_forward": True,
        }, f"{arm} exposure")
        paths.extend((source, artifacts / "source_batches.jsonl"))
    if arm == "mask":
        spatial = artifacts / "spatial_receipt.json"
        expect_fields(archived.read_json(spatial), {
            "complete": True, "calls": STEPS, "removed": REMOVED, "denominator": 8,
            "extra_encoder_forwards": 0, "new_parameters": 0,
        }, "mask spatial scope")
        paths.extend((spatial, artifacts / "spatial_calls.jsonl", artifacts / "first_spatial_gradient.npz"))
    expected = {f"weights_e{i}.pth" for i in range(5, 41, 5)} | {"weights_best.pth"}
    require({p.name for p in artifacts.glob("*.pth")} == expected, f"{arm}: incomplete checkpoint family")
    best = payload(artifacts / "weights_best.pth")
    matches = [i for i in range(5, 41, 5) if payload(artifacts / f"weights_e{i}.pth") == best]
    require(bool(matches), f"{arm}: own-best payload has no matching periodic checkpoint")
    paths.extend(artifacts / name for name in sorted(expected))
    return artifacts, {
        "run": str(run), "best_matching_epochs": matches,
        "archived_file_sha256": {str(path): shared.file_sha256(path) for path in paths},
    }


def check_batch(batch, i, name):
    expect_fields(batch, {"call": i + 1, "epoch": i // 38 + 1, "step": i % 38}, f"{name} batch")
    require(len(batch["records"]) == 8, f"{name}: batch does not have eight records")


def replay_matches(reference, actual, source_logs, spatial_logs, mapping, spatial_verify, mask_dir):
    removed = 0
    foreign_files = set()
    max_loss_error = 0.
    for i, ref in enumerate(reference):
        check_batch(ref, i, "archived P43")
        for arm in ARMS:
            check_batch(actual[arm][i], i, arm)
        for arm in ("exposure", "mask"):
            check_batch(source_logs[arm][i], i, arm + " source")
        flags = []
        for j, native in enumerate(ref["records"]):
            fields = {key: native[key] for key in NATIVE_RECORD_FIELDS}
            for arm in ARMS:
                expect_fields(actual[arm][i]["records"][j], fields, f"{arm} P43 call {i + 1}/{j}")
            satellite = native["satellite"]
            # Seed 43 changes the sample schedule, retaining the fixed exposure assignment rule.
            salt = f"SOURCE_EXPOSURE42:{ref['epoch']}:{native['row']}".encode("ascii")
            foreign = satellite in mapping and hashlib.sha256(salt).digest()[0] < 128
            flags.append(foreign)
            if foreign:
                foreign_files.add(mapping[satellite])
                removed += 1
            accepted = {
                "row": native["row"], "epoch": ref["epoch"], "cell": native["cell"],
                "satellite": satellite, "native_ir": native["ir"], "active": foreign,
                "foreign": mapping[satellite] if foreign else "",
                "native_IR_sha256": native["donor_sha256"], "native_SAT_sha256": native["source_sha256"],
                "FDA_output_sha256": native["output_sha256"], "replayed_rng_equal": True,
                "SAT_ids_unchanged": True, "accelerator_RNG_used": False,
            }
            a, b = (source_logs[arm][i]["records"][j] for arm in ("exposure", "mask"))
            for arm, rec in (("exposure", a), ("mask", b)):
                expect_fields(rec, accepted, f"{arm} source call {i + 1}/{j}")
                require(bool(re.fullmatch("[0-9a-f]{64}", rec["model_IR_sha256"])),
                        f"{arm}: missing actual IR input hash")
            require(a["model_IR_sha256"] == b["model_IR_sha256"],
                    "Exposure and mask used different actual model IR tensors")
            require((a["model_IR_sha256"] != native["donor_sha256"]) == foreign,
                    "Actual model IR tensor does not agree with the fixed replacement flag")
        spatial = spatial_logs[i]
        expect_fields(spatial, {"call": i + 1, "foreign": flags, "removed": sum(flags),
                                "denominator": 8, "original_branch": not any(flags)}, "spatial branch")
        require(all(type(v) is bool for v in spatial["foreign"]), "Invalid mask flag type")
        error = abs(spatial_verify.loss64(spatial["cosine"], flags) - spatial["loss"])
        require(math.isfinite(error) and error <= 2e-6, f"Masked spatial loss deviation at batch {i + 1}")
        max_loss_error = max(max_loss_error, error)
    require(removed == REMOVED and foreign_files == set(mapping.values()), "Unexpected source schedule coverage")

    import numpy as np

    with np.load(mask_dir / "first_spatial_gradient.npz", allow_pickle=False) as trace:
        gradient = spatial_verify.verify_first_trace(trace, spatial_logs)
        spatial_verify.verify_captured_scaled_zero(trace)
    return {"native_batches_verified_per_arm": STEPS, "actual_exposure_events_per_arm": removed,
            "unique_foreign_images": len(foreign_files), "max_mask_loss_error": max_loss_error,
            "first_spatial_gradient_check": gradient}


def score_fly2(project, data, manifest, artifacts, output, archived):
    expected = shared.build_fly2_protocol(data, manifest)
    prefixes = {arm: path.relative_to(project).as_posix() for arm, path in artifacts.items()}
    result = output / "fly2_rankings.json"
    with (output / "fly2_inference.log").open("x", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-B", "prep/eval_branch_results.py",
                        "--flight-dir", str(data), "--out", str(result), "--dirs", *prefixes.values()],
                       cwd=project, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=2700)
    report = archived.read_json(result)
    scores = {}
    for arm, prefix in prefixes.items():
        scores[arm] = shared.recompute_fly2(report, expected, prefix)
        for tag in ("best", "e40"):
            name = f"weights_{tag}.pth"
            require(report["checkpoints"][f"{prefix}/{name}"]["sha256"]
                    == shared.file_sha256(artifacts[arm] / name), f"{arm}: FLY2 checkpoint binding failed")
    return scores


def score_fly1(project, manifest, artifacts, reference, protocol, archived, output):
    scores = {}
    for arm, path in artifacts.items():
        arm_output = output / f"fly1_{arm}"
        arm_output.mkdir()
        print(f"FLY1 candidate encoding: {arm}", flush=True)
        scores[arm] = shared.score_fly1(project, manifest, path / "weights_e40.pth", reference,
                                        protocol, archived, arm_output, archived.Deadline())
        gc.collect()
        import torch

        torch.npu.empty_cache()
    return scores


def delta(a, b):
    return {k: a[k] - b[k] for k in METRICS}


def evaluate_gate(fly2, fly1, gate):
    checks = {}
    for ckpt in ("best", "e40"):
        comparison = delta(fly2["mask"][ckpt], fly2["ordinary"][ckpt])
        checks[f"FLY2/{ckpt}"] = {k: {"delta_pp": comparison[k], "minimum_pp": target,
                                     "passed": comparison[k] >= target}
                                     for k, target in (("mAP", 1.), ("R@1", 0.))}
    for group in FLY1_GROUPS:
        comparison = delta(fly1["mask"][group], fly1["exposure"][group])
        checks[f"FLY1/{group}"] = {k: {"delta_pp": comparison[k], "minimum_pp": 0.,
                                      "passed": comparison[k] >= 0.}
                                     for k in ("mAP", "R@1")}
    passed = all(row["passed"] for check in checks.values() for row in check.values())
    require(passed == gate.joint_gate(fly2["mask"], fly2["ordinary"], fly1["mask"], fly1["exposure"]),
            "Seed 43 per-metric decisions differ from the frozen joint-gate formula")
    return checks, passed


def publish_metrics(output, fly2, fly1, deltas):
    with (output / "metrics.tsv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream, delimiter="\t")
        table.writerow(["seed", "train_arm", "development_protocol", "checkpoint", *METRICS])
        for arm in ARMS:
            for tag, scores in fly2[arm].items():
                table.writerow([43, arm, "FLY2_33_full850", tag, *(scores[k] for k in METRICS)])
            for name, scores in fly1[arm].items():
                table.writerow([43, arm, f"FLY1_54_full1974_{name}", "e40", *(scores[k] for k in METRICS)])
    with (output / "deltas_pp.tsv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream, delimiter="\t")
        table.writerow(["seed", "comparison", "development_protocol", "checkpoint_or_group", *METRICS])
        for name, values in deltas.items():
            for flight, rows in values.items():
                for group, scores in rows.items():
                    table.writerow([43, name, flight, group, *(scores[k] for k in METRICS)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    for arm in ARMS:
        parser.add_argument(f"--{arm}-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fly1-cache", type=Path)
    parser.add_argument("--p43-ledger", type=Path)
    args = parser.parse_args()
    project, output = args.project.resolve(), args.output.resolve()
    runs = {arm: getattr(args, f"{arm}_run").resolve() for arm in ARMS}
    require(len(set(runs.values())) == 3 and all(project / "runs" in run.parents for run in runs.values()),
            "Expected three distinct completed run directories under PROJECT/runs")
    require(project not in Path(__file__).resolve().parents, "Use this adapter outside the frozen project")
    sys.dont_write_bytecode = True
    os.environ.update(NO_ALBUMENTATIONS_UPDATE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TIMM_CHECK_FOR_UPDATES="0", PYTHONDONTWRITEBYTECODE="1")
    # Keep virtual Torch registry paths outside the frozen dependency tree.
    os.chdir(Path(__file__).resolve().parent)
    study = project / "source_spatial_scope_20261028"
    manifest_path = study / "final_consumed_manifest.json"
    require(shared.file_sha256(manifest_path) == shared.MANIFEST_SHA, "Archived protocol manifest changed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evaluator_path = project / "native_retention_20261024/fly1_eval.py"
    protocol_path = project / "source_exposure_fly1_validation_20261024/protocol.py"
    scope_path = project / "source_exposure_control_20261024/scope.json"
    mask_verify_path = study / "verify.py"
    for path in (evaluator_path, protocol_path, scope_path, mask_verify_path,
                 *(project / x for x in shared.FROZEN_EVAL_SOURCES)):
        shared.bind_file(manifest, path)
    archived = shared.load_module(evaluator_path, "_scope43_archived_fly1")
    _checked_manifest, watches = archived.load_preflight(study)
    verify_spatial = shared.load_module(mask_verify_path, "_scope43_spatial_receipt")
    gate = shared.load_module(project / "native_retention_20261024/protocol.py", "_scope43_gate")
    payload = shared.load_module(project / "prep/strong_dac_repeat.py", "_scope43_payload").payload_digest
    data = project.parent / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"

    input_log = args.p43_ledger or project.parent / ".transfer_20261220/seed43_replication/P43_fda_batches.jsonl"
    require(shared.file_sha256(input_log) == P43_SHA, "Canonical seed-43 FDA input ledger changed")
    reference = jsonl(input_log)
    active_images = sum(rec["active"] for batch in reference for rec in batch["records"])
    config = {arm: cfg_from_run(path, arm) for arm, path in runs.items()}
    require(config["ordinary"] == config["exposure"] == config["mask"],
            "Matched arms have different common trainer configurations")
    artifacts, training = {}, {}
    for arm, run in runs.items():
        artifacts[arm], training[arm] = completed_fit(run, arm, archived, active_images, payload)
    traces = {arm: jsonl(path / "fda_batches.jsonl") for arm, path in artifacts.items()}
    sources = {arm: jsonl(artifacts[arm] / "source_batches.jsonl") for arm in ("exposure", "mask")}
    mapping = archived.read_json(scope_path)["mapping"]
    require(len(mapping) == len(set(mapping.values())) == 44, "Frozen cross-flight pool shape changed")
    replay = replay_matches(reference, traces, sources, jsonl(artifacts["mask"] / "spatial_calls.jsonl"),
                            mapping, verify_spatial, artifacts["mask"])

    # Seed-42 reference artifacts authenticate the FLY1 model inputs and protocol only.
    cache = args.fly1_cache or project / "source_exposure_fly1_validation_20261024"
    fly1_reference = archived.authenticate_reference(cache)
    protocol = archived.load_protocol(protocol_path)
    output.mkdir()
    fly2 = score_fly2(project, data, manifest, artifacts, output, archived)
    fly1 = score_fly1(project, manifest, artifacts, fly1_reference, protocol, archived, output)
    check, passed = evaluate_gate(fly2, fly1, gate)
    deltas = {
        f"mask_minus_{arm}": {
            "FLY2": {k: delta(fly2["mask"][k], fly2[arm][k]) for k in ("best", "e40")},
            "FLY1": {k: delta(fly1["mask"][k], fly1[arm][k]) for k in fly1["mask"]},
        } for arm in ("ordinary", "exposure")
    }
    publish_metrics(output, fly2, fly1, deltas)
    archived.verify_files(watches)
    archived.save_json(output / "summary.json", {
        "scope": "matched_seed43_development_check",
        "seed": 43, "training": training, "common_training_config": config["ordinary"], "replay": replay,
        "canonical_p43_input_ledger": {"path": str(input_log), "sha256": P43_SHA},
        "fly2_own_best_and_e40": fly2, "fly1_fixed_e40": fly1, "deltas_pp": deltas,
        "per_metric_gate": check, "development_thresholds_met": passed,
        "seed42_cache_used_as_protocol_witness_only": True,
        "fly1_protocol_witness_sha256": fly1_reference["authenticated_files"],
        "historical_controller_completed": False, "full_original_closure_sha_validation": False,
        "independent_final_test": False, "new_algorithm_proven": False,
    })
    print(json.dumps({"seed": 43, "development_thresholds_met": passed,
                      "per_metric_gate": check}, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
