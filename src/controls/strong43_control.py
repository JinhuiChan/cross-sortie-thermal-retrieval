"""Native-only seed-43 Strong DAC with the matched FastSearch runtime and protocol."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent.parent
PROJECT = ROOT / "cross_modal_retrieval"
PREP = PROJECT / "prep"
FDA = PROJECT / "fda_pair_20261020"
DATA = ROOT / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
ARCHIVE = ROOT / ".transfer_20261220/seed43_replication"
SEED, EPOCHS, BATCH, STEPS_PER_EPOCH = 43, 40, 8, 38
STEPS = EPOCHS * STEPS_PER_EPOCH
ARM = "strong_dac_native"
REFERENCE = (PROJECT / "runs/seed43_mask_20261220T140228Z_y3TYbG"
             / "matched_postfit_environment_checked/summary.json")
MANIFEST = PROJECT / "source_spatial_scope_20261028/final_consumed_manifest.json"
INITIAL = Path.home() / ".cache/torch/hub/checkpoints/convnext_base_22k_1k_224.pth"
PINS = {
    ROOT / "run_source_scope_ascend.py": "094ca9792aefa49a1e3a2bc6ae89c9ad8e4205ee9b1a00d247508dcc733145c7",
    ARCHIVE / "seed43_driver.py": "c2592a8588b8a363c20ca27086c9ebb3a376bd17456e29521c203f858ddcace3",
    ARCHIVE / "P43_fda_batches.jsonl": "3ec834ead907b22152158ed2e1961116a4af7dc93f00ac9c0cc23f8e89055ef7",
    PREP / "strong_dac_repeat.py": "bcccec8c1cc799d6c32c7ceeda60ec0f0f2bef2cf5772731f202f863ca16d9ae",
    PREP / "train_branch_balanced_dsa.py": "cd3c75b77e34e381a799b6eb26299248a1a4156de11d010e287c3b81a8c539bd",
    PREP / "fda_frozen_train_20261020.py": "0e61f421f7639855bf148ccbc6cb0f1ebbdfbc3744f512eacb735017afa67121",
    FDA / "train_fda_pair.py": "9a92dafbace1daa068fb282014a72c3d5bec73cafc91b747b5c4de448d1d4edc",
    ROOT / "scope42_postfit.py": "f8e4c79302d7df310f83b141e323c43ab1bf86210cfee6465eab7cf0f0cd78f8",
    ROOT / "scope43_postfit.py": "c945a370b9860c2f80b6987e49073a488bd963b71749a4e5779b7751bb0bd8a9",
    MANIFEST: "876f6c1d92848ba4b30ba07f010b7a1cf4f35f2707ba3055b1076e5a9bdb2319",
    REFERENCE: "d48d6fa98d1ad3052036e8d35e283e372799329a3b963991362c9589d39337c7",
    INITIAL: "8afbd1fa254629e6db80df9822908a83c741bfe98778f58851a15c1639a80453",
}
ORDINARY_LOG_SHA = "1d6a852132a28d38fe35ae6b423497fbb765315b7445dc2e59a245564f29bc07"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def preflight():
    pins = dict(PINS)
    for path, expected in pins.items():
        require(sha(path) == expected, f"Frozen source or input changed: {path}")
    summary = json.loads(REFERENCE.read_bytes())
    ordinary_log = Path(summary["training"]["ordinary"]["run"]) / "training.log"
    require(sha(ordinary_log) == ORDINARY_LOG_SHA, "Seed-43 ordinary training log changed")
    pins[ordinary_log] = ORDINARY_LOG_SHA

    frozen = json.loads(MANIFEST.read_bytes())
    for path in (PREP / "scaled_backward.py", PREP / "branch_balanced_dsa.py", DATA / "splits.csv"):
        if path == DATA / "splits.csv" and str(path) not in frozen:
            continue  # Older manifests name the split by view in this dataset.
        expected = frozen[str(path)]
        require(sha(path) == expected, f"Frozen dependency changed: {path}")
        pins[path] = expected
    ledger = read_jsonl(ARCHIVE / "P43_fda_batches.jsonl")
    require(len(ledger) == STEPS, "P43 batch ledger incomplete")
    return pins, summary, ordinary_log, ledger


class NativeAudit:
    """Verify each native batch and yield its original tensors without alteration."""

    def __init__(self, loader, ledger, array_sha, stream):
        self.loader = loader
        self.ledger = ledger
        self.array_sha = array_sha
        self.stream = stream
        self.epoch = self.calls = 0
        require(len(loader.dataset.rows) == 781 and len(loader.dataset.cells_unique) == 306,
                "Native training split differs from the certified 781 rows / 306 classes")

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.epoch += 1
        ds = self.loader.dataset
        for step, batch in enumerate(self.loader):
            q, s, ids, labels = batch
            rows = ds.samples[step * BATCH:(step + 1) * BATCH]
            current = self.ledger[self.calls]
            count = self.calls + 1
            require((current["call"], current["epoch"], current["step"]) == (count, self.epoch, step)
                    and len(current["records"]) == len(rows) == len(ids) == BATCH,
                    f"Native batch schedule drift at call {count}")
            native_s, native_q = s.numpy(), q.numpy()
            for position, (row, expected) in enumerate(zip(rows, current["records"])):
                native = {
                    "row": int(row), "satellite": ds.sat[row], "ir": ds.ground[row],
                    "cell": int(ids[position]), "source_sha256": self.array_sha(native_s[position]),
                    "donor_sha256": self.array_sha(native_q[position]),
                }
                require(native["cell"] == ds.cell[row] and int(labels[position]) == ds.cls[row]
                        and all(native[key] == expected[key] for key in native),
                        f"Native row, image or label drift at call {count}, position {position}")
            self.calls = count
            self.stream.write(json.dumps({"call": count, "epoch": self.epoch, "step": step,
                                          "rows": [int(row) for row in rows]}) + "\n")
            self.stream.flush()
            yield batch


def train(run):
    pins, _, _, ledger = preflight()
    sys.path[:0] = [str(FDA), str(PREP), str(ROOT)]
    import strong_dac_repeat
    import train_fda_pair as fda
    from run_source_scope_ascend import configure_runtime

    require(Path(fda.__file__).resolve() == (FDA / "train_fda_pair.py").resolve(),
            "Unexpected FDA archival installer")
    configure_runtime(fda)
    trainer = fda.install_historical()
    import train_branch_balanced_dsa as branch

    require(Path(trainer.__file__).resolve() == (PREP / "fda_frozen_train_20261020.py").resolve()
            and branch.train is trainer, "Unexpected training implementation")
    out = run / "artifacts"
    out.mkdir()
    args = strong_dac_repeat.command(DATA, out)[2:]
    position = args.index("--seed") + 1
    require(args[position] == "42" and args[args.index("--branch-dsa") + 1] == "off",
            "Historical Strong DAC command differs")
    args[position] = str(SEED)
    sys.argv = [str(PREP / "train_branch_balanced_dsa.py"), *args]
    write_json(run / "prefit.json", {"scope": ARM, "args": sys.argv, "fda_enabled": False,
               "encoder_input_replacements": 0, "dsa_mask_enabled": False,
               "pins": {str(path): expected for path, expected in pins.items()},
               "python": sys.version, "torch": trainer.torch.__version__})
    load_native = trainer.DataLoader
    backward_unscaled = trainer.backward_unscaled
    loaders, finite = [], []

    with (out / "native_calls.jsonl").open("x", encoding="utf-8") as native_log, \
            (out / "finite_calls.jsonl").open("x", encoding="utf-8") as finite_log:
        def loader(*args, **kwargs):
            require(not loaders, "Unexpected second training loader")
            audited = NativeAudit(load_native(*args, **kwargs), ledger, fda.array_sha, native_log)
            loaders.append(audited)
            return audited

        def check_backward(loss, params, scale):
            params = list(params)
            torch = trainer.torch
            require(scale == 65536 and bool(torch.isfinite(loss).all().item()),
                    "Nonfinite loss or changed backward scale")
            backward_unscaled(loss, params, scale)
            grads = [p.grad for p in params if p.grad is not None]
            passed = bool(grads) and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item())
            finite.append(passed)
            finite_log.write(json.dumps({"call": len(finite), "loss": float(loss.item()),
                                         "finite_before_clip": passed, "gradient_tensors": len(grads)}) + "\n")
            finite_log.flush()
            require(passed, f"Nonfinite gradient at step {len(finite)}")

        trainer.DataLoader = loader
        trainer.backward_unscaled = check_backward
        try:
            branch.main()
        finally:
            trainer.DataLoader = load_native
            trainer.backward_unscaled = backward_unscaled
    require(len(loaders) == 1 and loaders[0].epoch == EPOCHS and loaders[0].calls == len(finite) == STEPS,
            "Incomplete native training budget")
    write_json(out / "native_receipt.json", {"complete": True, "epochs": EPOCHS, "calls": STEPS,
               "native_rows_verified": STEPS * BATCH, "finite_calls_before_clip": len(finite),
               "fda_enabled": False, "input_replacements": 0, "masked_dsa_terms": 0})


def verify_training(run, ordinary_log):
    text = (run / "training.log").read_text(encoding="utf-8", errors="replace")
    ordinary = ordinary_log.read_text(encoding="utf-8", errors="replace")

    def config(contents):
        matches = re.findall(r"\[CFG\] ([^\n]+)", contents)
        require(len(matches) == 1, "Expected exactly one configuration line")
        values = dict(re.findall(r"(\w+)=([^\s]*)", matches[0]))
        values.pop("out")
        return values

    def guards(contents):
        return [line[line.index("[GUARD]"):] for line in contents.splitlines() if "[GUARD]" in line]

    require(config(text) == config(ordinary), "Common seed43 training configuration differs")
    require(len(guards(text)) == 56 and guards(text) == guards(ordinary), "Native sampler or RNG guard drift")
    require([int(x) for x in re.findall(r"\[epoch (\d+)/40\]", text)] == list(range(1, EPOCHS + 1)),
            "Training did not complete 40 epochs")
    require("[BUDGET] n_epoch_samples=306 steps/epoch=38 total_updates=1520" in text
            and re.search(r"(?m)^DONE best_sat2drone_mAP=", text), "Missing completion or budget evidence")
    out = run / "artifacts"
    receipt = json.loads((out / "native_receipt.json").read_bytes())
    require(receipt["complete"] and receipt["native_rows_verified"] == STEPS * BATCH
            and receipt["input_replacements"] == receipt["masked_dsa_terms"] == 0,
            "Native audit receipt differs from the baseline design")
    logs = read_jsonl(out / "finite_calls.jsonl")
    require(len(logs) == STEPS and all(row["finite_before_clip"] for row in logs), "Gradient audit incomplete")
    return out


def evaluate(run):
    _, summary, ordinary, _ = preflight()
    artifacts = verify_training(run, ordinary)
    sys.path.insert(0, str(ROOT))
    import scope42_postfit as shared
    import scope43_postfit as matched

    study = MANIFEST.parent
    evaluator_path = PROJECT / "native_retention_20261024/fly1_eval.py"
    shared.bind_file(json.loads(MANIFEST.read_bytes()), evaluator_path)
    evaluator = shared.load_module(evaluator_path, "_strong43_fly1")
    manifest, watches = evaluator.load_preflight(study)
    for name in shared.FROZEN_EVAL_SOURCES:
        shared.bind_file(manifest, PROJECT / name)
    reference = evaluator.authenticate_reference(PROJECT / "source_exposure_fly1_validation_20261024")
    protocol_source = PROJECT / "source_exposure_fly1_validation_20261024/protocol.py"
    shared.bind_file(manifest, protocol_source)
    protocol = evaluator.load_protocol(protocol_source)
    output = run / "postfit"
    output.mkdir()
    arms = {ARM: artifacts}
    fly2 = matched.score_fly2(PROJECT, DATA, manifest, arms, output, evaluator)[ARM]
    fly1 = matched.score_fly1(PROJECT, manifest, arms, reference, protocol, evaluator, output)[ARM]
    evaluator.verify_files(watches)
    result = {
        "scope": "seed43_strong_dac_native_matched_development_check",
        "native_audit": json.loads((artifacts / "native_receipt.json").read_bytes()),
        "reference_sha256": PINS[REFERENCE],
        "strong_dac_fly2_own_best_and_e40": fly2,
        "strong_dac_fly1_fixed_e40": fly1,
        "other_arm_fly2_own_best_and_e40": summary["fly2_own_best_and_e40"],
        "other_arm_fly1_fixed_e40": summary["fly1_fixed_e40"],
        "independent_final_test": False,
        "checkpoints": {name: sha(artifacts / name) for name in ("weights_best.pth", "weights_e40.pth")},
        "files": {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    write_json(output / "summary.json", result)
    print("Strong DAC full-gallery scores", json.dumps([fly2, fly1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "train", "evaluate"))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        pins, _, _, _ = preflight()
        print(json.dumps({str(path): expected for path, expected in pins.items()}, ensure_ascii=False, indent=2))
    elif args.run is None:
        parser.error("--run is required for training and evaluation")
    elif args.action == "train":
        train(args.run.resolve())
    else:
        evaluate(args.run.resolve())
