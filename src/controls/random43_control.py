"""Batch-count-matched random DSA control using the existing seed-43 runtime."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent.parent
PROJECT = ROOT / "cross_modal_retrieval"
REPLICA = HOME.parent / "seed43_replication"
REFERENCE = PROJECT / "runs/seed43_mask_20261220T140228Z_y3TYbG/matched_postfit_environment_checked/summary.json"
REFERENCE_SHA = "d48d6fa98d1ad3052036e8d35e283e372799329a3b963991362c9589d39337c7"
ARM = "source_random_scope_20261221"
RULE = "FastSearch-seed43-DSA-count-matched-random-mask-20261221"
BATCH = 8
STEPS = 1520


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def records(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def mask_for_call(call, count):
    order = sorted(
        range(BATCH),
        key=lambda position: hashlib.sha256(f"{RULE}:{call}:{position}".encode("ascii")).digest(),
    )
    selected = set(order[:count])
    return [position in selected for position in range(BATCH)]


def reference_data():
    if sha(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Matched reference summary differs from its audited copy")
    summary = json.loads(REFERENCE.read_bytes())
    exposure = summary["training"]["exposure"]
    items = exposure["archived_file_sha256"]
    artifacts = Path(exposure["run"]) / "artifacts"
    source = artifacts / "source_batches.jsonl"
    fda = artifacts / "fda_batches.jsonl"
    for path in (source, fda):
        if items[str(path)] != sha(path):
            raise ValueError(f"Matched archived inputs changed: {path}")
    return summary, source, fda


def plan():
    _, source, _ = reference_data()
    rows = records(source)
    if len(rows) != STEPS:
        raise ValueError("Exposure ledger is incomplete")
    masks = []
    for call, row in enumerate(rows, 1):
        flags = [record["active"] for record in row["records"]]
        if call != row["call"] or len(flags) != BATCH or any(type(flag) is not bool for flag in flags):
            raise ValueError(f"Bad source ledger entry: {call}")
        masks.append({"call": call, "foreign": flags, "mask": mask_for_call(call, sum(flags))})
    if sum(sum(entry["mask"]) for entry in masks) != 884:
        raise ValueError("Wrong removal budget")
    return masks


def prepare():
    source = REPLICA / "project/source_spatial_scope_20261028"
    destination = REPLICA / "project" / ARM
    text = (source / "train.py").read_text(encoding="utf8")
    edits = [
        ("import numpy as np", "import numpy as np\nfrom random43_control import mask_for_call"),
        ("flags=state['flags'];assert flags is not None",
         "foreign=state['flags'];assert foreign is not None\n"
         "                flags=mask_for_call(state['calls']+1,sum(foreign))"),
        ("foreign=flags,removed=sum(flags)", "foreign=foreign,removed_mask=flags,removed=sum(flags)"),
        ("foreign=np.array(flags,dtype=np.bool_),call=state['calls']+1)",
         "foreign=np.array(foreign,dtype=np.bool_),mask=np.array(flags,dtype=np.bool_),call=state['calls']+1)"),
        ("foreign=first['foreign'],call=first['call'],",
         "foreign=first['foreign'],removed_mask=first['mask'],call=first['call'],"),
    ]
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected frozen training statement: {old}")
        text = text.replace(old, new, 1)
    compile(text, str(destination / "train.py"), "exec")
    masks = plan()
    overlap = sum(
        a and b for row in masks for a, b in zip(row["foreign"], row["mask"])
    )
    receipt = {
        "strategy": RULE, "seed": 43, "batch_size": BATCH, "scheduled_calls": STEPS,
        "terms_removed": 884, "foreign_terms_removed": overlap,
        "native_terms_removed": 884 - overlap, "reference_sha256": REFERENCE_SHA,
    }
    destination.mkdir()
    (destination / "spatial.py").symlink_to(source / "spatial.py")
    with (destination / "train.py").open("x", encoding="utf8") as output:
        output.write(text)
    write_json(HOME / "planned_masks.json", masks)
    write_json(HOME / "design_receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


def train(run):
    import importlib.util

    source = REPLICA / "seed43_driver.py"
    spec = importlib.util.spec_from_file_location("_matched_seed43", source)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.MASK = ARM
    driver.train("mask", run / "artifacts")


def verify(run):
    _, source, fda = reference_data()
    artifacts = run / "artifacts"
    for current, previously in (("source_batches.jsonl", source), ("fda_batches.jsonl", fda)):
        if sha(artifacts / current) != sha(previously):
            raise ValueError(f"Identical training input audit failed: {current}")
    text = (run / "training.log").read_text(encoding="utf8", errors="replace")
    if [int(x) for x in re.findall(r"\[epoch (\d+)/40\]", text)] != list(range(1, 41)):
        raise ValueError("Control did not finish 40 epochs")
    finite = records(artifacts / "finite_calls.jsonl")
    if len(finite) != STEPS or any(not row["finite_before_clip"] for row in finite):
        raise ValueError("Control has incomplete or non-finite steps")
    schedule = json.loads((HOME / "planned_masks.json").read_bytes())
    log = records(artifacts / "spatial_calls.jsonl")
    if len(log) != len(schedule) or any(
        logged["call"] != expected["call"] or logged["foreign"] != expected["foreign"]
        or logged["removed_mask"] != expected["mask"] or logged["removed"] != sum(expected["mask"])
        or logged["denominator"] != BATCH
        for logged, expected in zip(log, schedule)
    ):
        raise ValueError("Control differs from the prefit matched mask schedule")
    import numpy as np

    with np.load(artifacts / "first_spatial_gradient.npz", allow_pickle=False) as archive:
        first = schedule[int(archive["call"]) - 1]
        mask = archive["removed_mask"]
        if not np.array_equal(mask, first["mask"]) or not np.array_equal(archive["foreign"], first["foreign"]):
            raise ValueError("First spatial gradient receipt has the wrong flags")
        if np.any(archive["du"][mask] != 0) or np.any(archive["dv"][mask] != 0):
            raise ValueError("Masked spatial gradient differs from zero")
    return artifacts


def evaluate(run):
    artifacts = verify(run)
    refs, _, _ = reference_data()
    os.chdir(HOME)
    sys.path.insert(0, str(ROOT))
    import scope42_postfit as shared
    import scope43_postfit as matched

    study = PROJECT / "source_spatial_scope_20261028"
    evaluator_path = PROJECT / "native_retention_20261024/fly1_eval.py"
    manifest_path = study / "final_consumed_manifest.json"
    shared.require(sha(manifest_path) == shared.MANIFEST_SHA, "Archived manifest changed")
    shared.bind_file(json.loads(manifest_path.read_bytes()), evaluator_path)
    evaluator = shared.load_module(evaluator_path, "_random43_fly1")
    manifest, watches = evaluator.load_preflight(study)
    for name in shared.FROZEN_EVAL_SOURCES:
        shared.bind_file(manifest, PROJECT / name)
    reference = evaluator.authenticate_reference(PROJECT / "source_exposure_fly1_validation_20261024")
    protocol_source = PROJECT / "source_exposure_fly1_validation_20261024/protocol.py"
    shared.bind_file(manifest, protocol_source)
    protocol = evaluator.load_protocol(protocol_source)
    output = run / "postfit"
    output.mkdir()
    arms = {"random_mask": artifacts}
    data = ROOT / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
    fly2 = matched.score_fly2(PROJECT, data, manifest, arms, output, evaluator)["random_mask"]
    fly1 = matched.score_fly1(PROJECT, manifest, arms, reference, protocol, evaluator, output)["random_mask"]
    evaluator.verify_files(watches)
    summary = {
        "scope": "seed43_matched_random_mask_development_check",
        "input_and_mask_ledger_verified": True,
        "design": json.loads((HOME / "design_receipt.json").read_bytes()),
        "random_fly2_own_best_and_e40": fly2,
        "random_fly1_fixed_e40": fly1,
        "other_arm_fly2_own_best_and_e40": refs["fly2_own_best_and_e40"],
        "other_arm_fly1_fixed_e40": refs["fly1_fixed_e40"],
        "independent_final_test": False,
        "files": {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    write_json(output / "summary.json", summary)
    print("Control full-gallery scores", json.dumps([fly2, fly1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.run is None:
        parser.error("--run is required for training and evaluation")
    elif args.action == "train":
        train(args.run.resolve())
    else:
        evaluate(args.run.resolve())
