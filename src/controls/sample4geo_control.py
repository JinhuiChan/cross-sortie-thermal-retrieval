"""Matched-protocol Sample4Geo (Symmetric InfoNCE, --dsa-gate 0 --cls-lambda 0.0) study.

Tests external retrieval paradigm generality under the exact same ConvNeXt-Base 384x384,
40-epoch / 1,520-update, batch-8 Ascend runtime and 4-tier (FLY2/FLY1/FLY3/IR-VL328) protocol:
  1. s43_sample4geo          : Pure Symmetric InfoNCE (seed 43, native)
  2. s43_sample4geo_hn       : Symmetric InfoNCE + bank hard-negative mining (seed 43, hn_k=4)
  3. s43_sample4geo_fda      : Symmetric InfoNCE + Paired FDA (seed 43)
  4. s43_sample4geo_exposure : Symmetric InfoNCE + Paired FDA + 44-anchor cross-sortie Exposure (seed 43)
  5. s44_sample4geo          : Pure Symmetric InfoNCE (seed 44, native)
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent.parent
PROJECT = ROOT / "cross_modal_retrieval"
PREP = PROJECT / "prep"
FDA = PROJECT / "fda_pair_20261020"
EXPOSURE_ORIG = PROJECT / "source_exposure_control_20261024"
MASK_ORIG = PROJECT / "source_spatial_scope_20261028"
REPLICA43 = ROOT / ".transfer_20261220/seed43_replication"
STAGE44 = ROOT / ".transfer_20261220/seed44_full_replication_20261222"
DATA = ROOT / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
MANIFEST = MASK_ORIG / "final_consumed_manifest.json"
INITIAL = Path.home() / ".cache/torch/hub/checkpoints/convnext_base_22k_1k_224.pth"

EPOCHS, BATCH, STEPS_PER_EPOCH = 40, 8, 38
STEPS = EPOCHS * STEPS_PER_EPOCH

ARM_SPECS = {
    "s43_sample4geo":          {"seed": 43, "hard_neg": False, "fda": False, "exposure": False},
    "s43_sample4geo_hn":       {"seed": 43, "hard_neg": True,  "fda": False, "exposure": False},
    "s43_sample4geo_fda":      {"seed": 43, "hard_neg": False, "fda": True,  "exposure": False},
    "s43_sample4geo_exposure": {"seed": 43, "hard_neg": False, "fda": True,  "exposure": True},
    "s44_sample4geo":          {"seed": 44, "hard_neg": False, "fda": False, "exposure": False},
}

PINS = {
    ROOT / "run_source_scope_ascend.py": "094ca9792aefa49a1e3a2bc6ae89c9ad8e4205ee9b1a00d247508dcc733145c7",
    PREP / "strong_dac_repeat.py": "bcccec8c1cc799d6c32c7ceeda60ec0f0f2bef2cf5772731f202f863ca16d9ae",
    PREP / "train_branch_balanced_dsa.py": "cd3c75b77e34e381a799b6eb26299248a1a4156de11d010e287c3b81a8c539bd",
    PREP / "fda_frozen_train_20261020.py": "0e61f421f7639855bf148ccbc6cb0f1ebbdfbc3744f512eacb735017afa67121",
    FDA / "train_fda_pair.py": "9a92dafbace1daa068fb282014a72c3d5bec73cafc91b747b5c4de448d1d4edc",
    ROOT / "scope42_postfit.py": "f8e4c79302d7df310f83b141e323c43ab1bf86210cfee6465eab7cf0f0cd78f8",
    ROOT / "scope43_postfit.py": "c945a370b9860c2f80b6987e49073a488bd963b71749a4e5779b7751bb0bd8a9",
    MANIFEST: "876f6c1d92848ba4b30ba07f010b7a1cf4f35f2707ba3055b1076e5a9bdb2319",
    INITIAL: "8afbd1fa254629e6db80df9822908a83c741bfe98778f58851a15c1639a80453",
}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_json(path: Path, data, overwrite=False):
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def source_active(epoch: int, row: int) -> bool:
    return hashlib.sha256(f"SOURCE_EXPOSURE42:{epoch}:{row}".encode("ascii")).digest()[0] < 128


def preflight():
    pins = dict(PINS)
    for p, expected in pins.items():
        require(sha(p) == expected, f"Frozen pin changed: {p}")
    frozen = json.loads(MANIFEST.read_bytes())
    for p in [
        PREP / "scaled_backward.py",
        PREP / "branch_balanced_dsa.py",
        DATA / "matches.csv",
        DATA / "splits/train-19zl.csv",
        DATA / "splits/val-19zl.csv",
        DATA / "splits/gallery.json",
    ]:
        require(sha(p) == frozen[str(p)], f"Frozen dependency changed: {p}")
        pins[p] = frozen[str(p)]
    return pins


def make_s4g_command(old_command, seed: int, hard_neg: bool):
    def s4g_command(data, out):
        args = old_command(data, out)
        i = args.index("--seed") + 1
        require(args[i] == "42", "Unexpected base seed")
        args[i] = str(seed)
        args.extend(["--dsa-gate", "0", "--cls-lambda", "0.0"])
        if hard_neg:
            args.extend(["--hard-neg", "1", "--hn-k", "4", "--hn-every", "1", "--hn-sample", "512"])
        return args
    return s4g_command


def make_replacement_dataset(base, train, fmap):
    sys.path.insert(0, str(EXPOSURE_ORIG))
    from source_control import capture, restore, same_state, state_digest, array_sha

    original_getitem = base.__getitem__
    torch = train.torch

    class ReplacementDataset(base):
        def __getitem__(self, index):
            row = int(self.samples[index])
            epoch = int(self.source_epoch)
            before = capture(torch)
            native = original_getitem(self, index)
            after = capture(torch)
            target = fmap.get(self.sat[row])
            active = target is not None and source_active(epoch, row)
            alternate = native
            replay_equal = True
            if active:
                native_path = (Path(self.data_root) / self.ground[row]).resolve()
                reader = train.read_img
                redirected = [0]

                def redirected_read(path):
                    if Path(path).resolve() == native_path:
                        redirected[0] += 1
                        return reader(target)
                    return reader(path)

                try:
                    train.read_img = redirected_read
                    restore(torch, before)
                    alternate = original_getitem(self, index)
                    replayed = capture(torch)
                    replay_equal = same_state(torch, replayed, after)
                    require(redirected[0] == 1 and replay_equal, "Private replay RNG mismatch")
                    require(all(torch.equal(native[k], alternate[k]) for k in (1, 2, 3)), "Replay changed SAT/id")
                finally:
                    train.read_img = reader
                    restore(torch, after)
            require(same_state(torch, capture(torch), after), "Post-getitem RNG drift")
            metadata = dict(
                row=row, epoch=epoch, active=bool(active), target=target if active else "",
                native_IR_sha256=array_sha(native[0]), model_IR_sha256=array_sha(alternate[0]),
                native_SAT_sha256=array_sha(native[1]), native_post_rng_sha256=state_digest(after),
                replayed_rng_equal=bool(replay_equal), SAT_ids_unchanged=True, accelerator_RNG_used=False,
            )
            return (*native, alternate[0], metadata)

    return ReplacementDataset


def train_arm(arm: str, run: Path):
    spec = ARM_SPECS[arm]
    seed = spec["seed"]
    pins = preflight()
    sys.path[:0] = [str(EXPOSURE_ORIG), str(FDA), str(PREP), str(ROOT)]
    import strong_dac_repeat
    import train_fda_pair as fda
    from run_source_scope_ascend import configure_runtime

    configure_runtime(fda)
    old_command = strong_dac_repeat.command
    strong_dac_repeat.command = make_s4g_command(old_command, seed, spec["hard_neg"])
    out = run / "artifacts"

    write_json(run / "prefit.json", {
        "arm": arm, **spec, "dsa_gate": 0, "cls_lambda": 0.0,
        "pins": {str(k): v for k, v in pins.items()}, "python": sys.version,
    })

    if not spec["fda"]:
        # Pure Sample4Geo or Sample4Geo + HN (no FDA)
        trainer = fda.install_historical()
        import train_branch_balanced_dsa as branch
        out.mkdir()
        args = strong_dac_repeat.command(DATA, out)[2:]
        sys.argv = [str(PREP / "train_branch_balanced_dsa.py"), *args]
        backward_unscaled = trainer.backward_unscaled
        finite = []
        with (out / "finite_calls.jsonl").open("x", encoding="utf-8") as flog:
            def check_backward(loss, params, scale):
                params = list(params)
                torch = trainer.torch
                require(scale == 65536 and bool(torch.isfinite(loss).all().item()), "Nonfinite loss")
                backward_unscaled(loss, params, scale)
                grads = [p.grad for p in params if p.grad is not None]
                ok = bool(grads) and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item())
                finite.append(ok)
                flog.write(json.dumps({"call": len(finite), "loss": float(loss.item()),
                                       "finite_before_clip": ok, "gradient_tensors": len(grads)}) + "\n")
                flog.flush()
                require(ok, f"Nonfinite gradient at step {len(finite)}")
            trainer.backward_unscaled = check_backward
            try:
                branch.main()
            finally:
                trainer.backward_unscaled = backward_unscaled
        require(len(finite) == STEPS, f"Incomplete updates: {len(finite)}")
        write_json(out / "s4g_receipt.json", {
            "arm": arm, "complete": True, "seed": seed, "epochs": EPOCHS, "calls": STEPS,
            "hard_neg": spec["hard_neg"], "fda_enabled": False, "replacements": 0,
            "dsa_gate": 0, "cls_lambda": 0.0,
        })
        return

    if not spec["exposure"]:
        # Sample4Geo + Paired FDA
        sys.argv = [str(FDA / "train_fda_pair.py"), *strong_dac_repeat.command(DATA, out)[2:]]
        fda.main()
        return

    # Sample4Geo + Paired FDA + 44-anchor cross-sortie Exposure (seed 43)
    require(seed == 43, "Exposure arm only configured for seed 43")
    scope = json.loads((REPLICA43 / "project/source_exposure_control_20261024/scope.json").read_text(encoding="utf-8"))
    fmap = {k: str(Path(v).resolve(strict=True)) for k, v in scope["mapping"].items()}
    expected_events = int(scope["expected_replacements"])
    require(len(fmap) == 44 and expected_events == 884, "Unexpected seed-43 exposure scope")
    ledger = read_jsonl(REPLICA43 / "P43_fda_batches.jsonl")
    require(len(ledger) == STEPS, "Incomplete P43 ledger")

    from source_control import NativeAdapter, array_sha
    old_install, old_loader = fda.install_historical, fda.Loader
    loaders = []

    class ExposureS4GLoader:
        def __init__(self, loader, torch, out_dir, stream):
            self.adapter = NativeAdapter(loader)
            self.original = old_loader(self.adapter, torch, out_dir, stream)
            self.adapter.owner = self.original
            self.out = out_dir
            self.stream = (out_dir / "source_batches.jsonl").open("x", encoding="utf-8")
            self.replacements = 0

        @property
        def epoch(self): return self.original.epoch
        @property
        def calls(self): return self.original.calls
        @property
        def active_images(self): return self.original.active_images
        def __len__(self): return len(self.original)
        def close(self): self.stream.close()

        def __iter__(self):
            ds = self.adapter.dataset
            for step, batch in enumerate(self.original):
                q, s, ids, classes = batch
                ref = ledger[self.calls - 1]
                require(ref["epoch"] == self.epoch and ref["step"] == step and ref["call"] == self.calls, "Schedule drift")
                records = []
                for j, ref_rec in enumerate(ref["records"]):
                    row = int(ds.samples[step * BATCH + j])
                    rec = {k: (v[j].item() if hasattr(v[j], "item") else v[j]) for k, v in self.adapter.metadata.items()}
                    target = fmap.get(ds.sat[row])
                    active = target is not None and source_active(self.epoch, row)
                    require(rec["row"] == row == ref_rec["row"] and rec["active"] == active, "Exposure drift")
                    require(rec["native_IR_sha256"] == array_sha(q[j]) == ref_rec["donor_sha256"], "Native IR donor drift")
                    require(array_sha(s[j]) == ref_rec["output_sha256"], "FDA output drift")
                    records.append(rec)
                self.replacements += sum(r["active"] for r in records)
                self.stream.write(json.dumps({"call": self.calls, "epoch": self.epoch, "step": step, "records": records}, allow_nan=False) + "\n")
                self.stream.flush()
                yield self.adapter.alternate, s, ids, classes

    def install():
        tr = old_install()
        tr.DACCitiesDataset = make_replacement_dataset(tr.DACCitiesDataset, tr, fmap)
        return tr

    def factory(loader, torch, out_dir, stream):
        v = ExposureS4GLoader(loader, torch, out_dir, stream)
        loaders.append(v)
        return v

    fda.install_historical = install
    fda.Loader = factory
    sys.argv = [str(FDA / "train_fda_pair.py"), *strong_dac_repeat.command(DATA, out)[2:]]
    complete = False
    try:
        fda.main()
        require(len(loaders) == 1 and loaders[0].replacements == expected_events and loaders[0].calls == STEPS,
                f"Exposure replacement mismatch: {loaders[0].replacements if loaders else -1}")
        complete = True
    finally:
        fda.install_historical, fda.Loader = old_install, old_loader
        for ldr in loaders:
            ldr.close()
        if out.exists():
            write_json(out / "source_receipt.json", {
                "arm": arm, "seed": seed, "complete": complete, "epochs": EPOCHS,
                "batch_calls": loaders[0].calls if loaders else 0,
                "replacements": loaders[0].replacements if loaders else 0,
                "expected_replacements": expected_events, "dsa_gate": 0, "cls_lambda": 0.0,
            })


def evaluate_arm(arm: str, run: Path):
    spec = ARM_SPECS[arm]
    preflight()
    artifacts = run / "artifacts"
    text = (run / "training.log").read_text(encoding="utf-8", errors="replace")
    require([int(x) for x in re.findall(r"\[epoch (\d+)/40\]", text)] == list(range(1, EPOCHS + 1)), "Incomplete 40 epochs")
    require("DONE best_sat2drone_mAP=" in text, "Missing DONE marker")

    sys.path.insert(0, str(ROOT))
    import scope42_postfit as shared
    import scope43_postfit as matched

    study = MANIFEST.parent
    evaluator_path = PROJECT / "native_retention_20261024/fly1_eval.py"
    shared.bind_file(json.loads(MANIFEST.read_bytes()), evaluator_path)
    evaluator = shared.load_module(evaluator_path, f"_{arm}_fly1")
    manifest, watches = evaluator.load_preflight(study)
    for name in shared.FROZEN_EVAL_SOURCES:
        shared.bind_file(manifest, PROJECT / name)
    reference = evaluator.authenticate_reference(PROJECT / "source_exposure_fly1_validation_20261024")
    protocol_source = PROJECT / "source_exposure_fly1_validation_20261024/protocol.py"
    shared.bind_file(manifest, protocol_source)
    protocol = evaluator.load_protocol(protocol_source)

    output = run / "postfit"
    output.mkdir()
    arms = {arm: artifacts}
    fly2 = matched.score_fly2(PROJECT, DATA, manifest, arms, output, evaluator)[arm]
    fly1 = matched.score_fly1(PROJECT, manifest, arms, reference, protocol, evaluator, output)[arm]
    evaluator.verify_files(watches)

    best_sha = sha(artifacts / "weights_best.pth")
    best_epochs = [e for e in range(5, 41, 5) if sha(artifacts / f"weights_e{e}.pth") == best_sha]

    result = {
        "scope": f"{arm}_matched_protocol_development_check",
        "arm": arm,
        **spec,
        "best_matching_epochs": best_epochs,
        "fly2_own_best_and_e40": fly2,
        "fly1_fixed_e40": fly1,
        "independent_final_test": False,
        "checkpoints": {name: sha(artifacts / name) for name in ("weights_best.pth", "weights_e40.pth")},
        "files": {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    write_json(output / "summary.json", result)
    print(f"{arm} full-gallery scores", json.dumps({"best_epochs": best_epochs, "fly2": fly2, "fly1": fly1}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "train", "evaluate"))
    parser.add_argument("--arm", choices=tuple(ARM_SPECS.keys()))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        pins = preflight()
        print(json.dumps({"status": "preflight_ok", "arms": list(ARM_SPECS.keys()), "pins_checked": len(pins)}, indent=2), flush=True)
    else:
        require(args.arm and args.run, "--arm and --run are required")
        if args.action == "train":
            train_arm(args.arm, args.run.resolve())
        else:
            evaluate_arm(args.arm, args.run.resolve())


if __name__ == "__main__":
    main()
