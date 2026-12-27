"""Matched 22-anchor / 432-event seed-43 control: cross-sortie exposure vs same-sortie alternative native view."""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent.parent
PROJECT = ROOT / "cross_modal_retrieval"
PREP = PROJECT / "prep"
FDA = PROJECT / "fda_pair_20261020"
EXPOSURE_ORIG = PROJECT / "source_exposure_control_20261024"
REPLICA = ROOT / ".transfer_20261220/seed43_replication"
DATA = ROOT / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
REFERENCE = PROJECT / "runs/seed43_mask_20261220T140228Z_y3TYbG/matched_postfit_environment_checked/summary.json"
MANIFEST = PROJECT / "source_spatial_scope_20261028/final_consumed_manifest.json"
P43_LEDGER = REPLICA / "P43_fda_batches.jsonl"
INITIAL = Path.home() / ".cache/torch/hub/checkpoints/convnext_base_22k_1k_224.pth"

SEED, EPOCHS, BATCH, STEPS_PER_EPOCH = 43, 40, 8, 38
STEPS = EPOCHS * STEPS_PER_EPOCH
EXPECTED_ELIGIBLE_ANCHORS = 22
EXPECTED_ELIGIBLE_EVENTS = 432
ALT_RULE = "FastSearch-seed43-alt-native-20261222"

PINS = {
    ROOT / "run_source_scope_ascend.py": "094ca9792aefa49a1e3a2bc6ae89c9ad8e4205ee9b1a00d247508dcc733145c7",
    P43_LEDGER: "3ec834ead907b22152158ed2e1961116a4af7dc93f00ac9c0cc23f8e89055ef7",
    PREP / "strong_dac_repeat.py": "bcccec8c1cc799d6c32c7ceeda60ec0f0f2bef2cf5772731f202f863ca16d9ae",
    PREP / "fda_frozen_train_20261020.py": "0e61f421f7639855bf148ccbc6cb0f1ebbdfbc3744f512eacb735017afa67121",
    FDA / "train_fda_pair.py": "9a92dafbace1daa068fb282014a72c3d5bec73cafc91b747b5c4de448d1d4edc",
    ROOT / "scope42_postfit.py": "f8e4c79302d7df310f83b141e323c43ab1bf86210cfee6465eab7cf0f0cd78f8",
    ROOT / "scope43_postfit.py": "c945a370b9860c2f80b6987e49073a488bd963b71749a4e5779b7751bb0bd8a9",
    MANIFEST: "876f6c1d92848ba4b30ba07f010b7a1cf4f35f2707ba3055b1076e5a9bdb2319",
    REFERENCE: "d48d6fa98d1ad3052036e8d35e283e372799329a3b963991362c9589d39337c7",
    INITIAL: "8afbd1fa254629e6db80df9822908a83c741bfe98778f58851a15c1639a80453",
}
ORDINARY_LOG_SHA = "1d6a852132a28d38fe35ae6b423497fbb765315b7445dc2e59a245564f29bc07"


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
    require(type(epoch) is int and type(row) is int and 1 <= epoch <= 40 and row >= 0, "Invalid epoch/row")
    return hashlib.sha256(f"SOURCE_EXPOSURE42:{epoch}:{row}".encode("ascii")).digest()[0] < 128


def preflight():
    pins = dict(PINS)
    for p, expected in pins.items():
        require(sha(p) == expected, f"Frozen pin changed: {p}")
    summary = json.loads(REFERENCE.read_bytes())
    ordinary_log = Path(summary["training"]["ordinary"]["run"]) / "training.log"
    require(sha(ordinary_log) == ORDINARY_LOG_SHA, "Seed-43 ordinary log changed")
    pins[ordinary_log] = ORDINARY_LOG_SHA

    frozen = json.loads(MANIFEST.read_bytes())
    for p in [DATA / "matches.csv", DATA / "splits/train-19zl.csv", DATA / "splits/val-19zl.csv", DATA / "splits/gallery.json"]:
        require(sha(p) == frozen[str(p)], f"Frozen data file changed: {p}")
        pins[p] = frozen[str(p)]
    ledger = read_jsonl(P43_LEDGER)
    require(len(ledger) == STEPS, "Incomplete P43 ledger")
    return pins, summary, ordinary_log, ledger


def build_design():
    pins, _, _, ledger = preflight()
    scope_path = REPLICA / "project/source_exposure_control_20261024/scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    require(scope["seed"] == SEED and len(scope["mapping"]) == 44, "Unexpected seed-43 scope")

    rows = list(csv.reader((DATA / "splits/train-19zl.csv").open(encoding="utf-8")))
    require(len(rows) == 781, "Expected 781 FLY2 train rows")
    by_sat = defaultdict(list)
    for idx, r in enumerate(rows):
        by_sat[r[0]].append((idx, r[1]))

    eligible_anchors = []
    fly1_mapping = {}
    alt_native_mapping = {}
    file_hashes = {}

    for sat in sorted(scope["mapping"]):
        views = sorted({g for _, g in by_sat[sat]})
        view_shas = {g: sha(DATA / g) for g in views}
        if len(views) >= 2:
            require(len(set(view_shas.values())) >= 2, f"Duplicate bytes across native views at {sat}")
            eligible_anchors.append(sat)
            f1_path = str(Path(scope["mapping"][sat]).resolve(strict=True))
            fly1_mapping[sat] = f1_path
            file_hashes[f1_path] = sha(Path(f1_path))
            for v in views:
                cands = [g for g in views if view_shas[g] != view_shas[v]]
                chosen = min(
                    cands,
                    key=lambda g: hashlib.sha256(f"{ALT_RULE}:{sat}:{v}:{g}".encode("ascii")).digest(),
                )
                abs_chosen = str((DATA / chosen).resolve(strict=True))
                alt_native_mapping[f"{sat}||{v}"] = abs_chosen
                file_hashes[abs_chosen] = view_shas[chosen]

    require(len(eligible_anchors) == EXPECTED_ELIGIBLE_ANCHORS, f"Expected 22 eligible anchors, got {len(eligible_anchors)}")
    eligible_set = set(eligible_anchors)

    events = []
    for idx, batch in enumerate(ledger):
        epoch, step = divmod(idx, STEPS_PER_EPOCH)
        require((batch["call"], batch["epoch"], batch["step"]) == (idx + 1, epoch + 1, step), "P43 schedule drift")
        for rec in batch["records"]:
            sat = rec["satellite"]
            row = rec["row"]
            nat_ir = rec["ir"]
            require(rows[row][0] == sat and rows[row][1] == nat_ir, "P43 row/file drift")
            if sat in eligible_set and source_active(batch["epoch"], row):
                events.append({
                    "call": batch["call"],
                    "epoch": batch["epoch"],
                    "step": step,
                    "row": row,
                    "cell": rec["cell"],
                    "satellite": sat,
                    "native_ir": nat_ir,
                    "fly1_target": fly1_mapping[sat],
                    "alt_native_target": alt_native_mapping[f"{sat}||{nat_ir}"],
                })
    require(len(events) == EXPECTED_ELIGIBLE_EVENTS, f"Expected 432 events, got {len(events)}")
    require(set(e["satellite"] for e in events) == eligible_set, "Not all 22 anchors visited")

    design = {
        "scope": "seed43_matched_22anchor_432event_cross_vs_same_sortie_control",
        "seed": SEED,
        "alt_selection_rule": ALT_RULE,
        "eligible_anchors_count": len(eligible_anchors),
        "eligible_events_count": len(events),
        "eligible_anchors": eligible_anchors,
        "fly1_mapping": fly1_mapping,
        "alt_native_mapping": alt_native_mapping,
        "target_file_sha256": file_hashes,
        "events": events,
        "p43_ledger_sha256": PINS[P43_LEDGER],
        "reference_summary_sha256": PINS[REFERENCE],
    }
    return design, pins, ledger


def make_subset_dataset(base, train, target_resolver):
    sys.path.insert(0, str(EXPOSURE_ORIG))
    from source_control import capture, restore, same_state, state_digest, array_sha

    original_getitem = base.__getitem__
    torch = train.torch

    class SubsetReplacementDataset(base):
        def __getitem__(self, index):
            row = int(self.samples[index])
            epoch = int(self.source_epoch)
            before = capture(torch)
            native = original_getitem(self, index)
            after = capture(torch)
            target = target_resolver(self.sat[row], self.ground[row])
            active = target is not None and source_active(epoch, row)
            alternate = native
            replay_equal = True
            if active:
                native_path = (Path(self.data_root) / self.ground[row]).resolve()
                require(Path(target).resolve() != native_path, "Replacement target equals native path")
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
                    require(redirected[0] == 1 and replay_equal, "Private replay RNG or path mismatch")
                    require(all(torch.equal(native[k], alternate[k]) for k in (1, 2, 3)), "Replay changed SAT/identity")
                finally:
                    train.read_img = reader
                    restore(torch, after)
            require(same_state(torch, capture(torch), after), "Post-getitem RNG drift")
            metadata = dict(
                row=row,
                epoch=epoch,
                active=bool(active),
                target=target if active else "",
                native_IR_sha256=array_sha(native[0]),
                model_IR_sha256=array_sha(alternate[0]),
                native_SAT_sha256=array_sha(native[1]),
                native_post_rng_sha256=state_digest(after),
                replayed_rng_equal=bool(replay_equal),
                SAT_ids_unchanged=True,
                accelerator_RNG_used=False,
            )
            return (*native, alternate[0], metadata)

    return SubsetReplacementDataset


def train_arm(arm: str, run: Path):
    require(arm in ("subset22_exposure", "subset22_alt_native"), f"Unknown arm: {arm}")
    design_path = STAGE / "design_subset22.json"
    design = json.loads(design_path.read_text(encoding="utf-8"))
    pins, _, _, ledger = preflight()
    # Verify target files unchanged
    for fpath, expected in design["target_file_sha256"].items():
        require(sha(Path(fpath)) == expected, f"Target file changed: {fpath}")

    if arm == "subset22_exposure":
        f1_map = design["fly1_mapping"]
        resolver = lambda sat, ground: f1_map.get(sat)
    else:
        alt_map = design["alt_native_mapping"]
        resolver = lambda sat, ground: alt_map.get(f"{sat}||{ground}")

    sys.path[:0] = [str(EXPOSURE_ORIG), str(FDA), str(PREP), str(ROOT)]
    import strong_dac_repeat
    import train_fda_pair as fda
    from run_source_scope_ascend import configure_runtime
    from source_control import NativeAdapter, array_sha

    configure_runtime(fda)
    old_install, old_loader = fda.install_historical, fda.Loader
    old_command = strong_dac_repeat.command

    def seed43_command(data, out):
        args = old_command(data, out)
        i = args.index("--seed") + 1
        require(args[i] == "42", "Unexpected base seed")
        args[i] = str(SEED)
        return args

    strong_dac_repeat.command = seed43_command
    out = run / "artifacts"
    write_json(run / "prefit.json", {
        "arm": arm,
        "seed": SEED,
        "eligible_anchors": design["eligible_anchors_count"],
        "expected_replacements": design["eligible_events_count"],
        "design_sha256": sha(design_path),
        "pins": {str(k): v for k, v in pins.items()},
        "python": sys.version,
    })

    loaders = []

    class AuditedSubsetLoader:
        def __init__(self, loader, torch, out_dir, stream):
            self.adapter = NativeAdapter(loader)
            self.original = old_loader(self.adapter, torch, out_dir, stream)
            self.adapter.owner = self.original
            self.out = out_dir
            self.stream = (out_dir / "source_batches.jsonl").open("x", encoding="utf-8")
            self.replacements = 0
            self.saved = False

        @property
        def epoch(self):
            return self.original.epoch

        @property
        def calls(self):
            return self.original.calls

        @property
        def active_images(self):
            return self.original.active_images

        def __len__(self):
            return len(self.original)

        def close(self):
            self.stream.close()

        def __iter__(self):
            ds = self.adapter.dataset
            for step, batch in enumerate(self.original):
                q, s, ids, classes = batch
                ref = ledger[self.calls - 1]
                require(ref["epoch"] == self.epoch and ref["step"] == step and ref["call"] == self.calls,
                        f"Schedule drift at call {self.calls}")
                records = []
                for j, ref_rec in enumerate(ref["records"]):
                    row = int(ds.samples[step * BATCH + j])
                    rec = {k: (v[j].item() if hasattr(v[j], "item") else v[j]) for k, v in self.adapter.metadata.items()}
                    target = resolver(ds.sat[row], ds.ground[row])
                    active = target is not None and source_active(self.epoch, row)
                    require(rec["row"] == row == ref_rec["row"] and rec["epoch"] == self.epoch, "Row/epoch drift")
                    require(int(ids[j]) == ds.cell[row] == ref_rec["cell"] and int(classes[j]) == ds.cls[row], "Identity drift")
                    require(rec["active"] == active and rec["target"] == (target if active else ""), "Target/active drift")
                    require(rec["replayed_rng_equal"] and rec["SAT_ids_unchanged"] and not rec["accelerator_RNG_used"], "Replay check failed")
                    h_nat_ir = array_sha(q[j])
                    h_nat_sat = array_sha(s[j])
                    h_mod_ir = array_sha(self.adapter.alternate[j])
                    require(rec["native_IR_sha256"] == h_nat_ir == ref_rec["donor_sha256"], "Native IR donor drift")
                    require(rec["native_SAT_sha256"] == array_sha(self.adapter.native[1][j]) == ref_rec["source_sha256"], "Native SAT drift")
                    require(h_nat_sat == ref_rec["output_sha256"], "FDA output drift")
                    require(rec["model_IR_sha256"] == h_mod_ir, "Model IR hash mismatch")
                    require((h_mod_ir != h_nat_ir) == active, "Model IR did not change iff active")
                    rec.update(
                        cell=int(ids[j]),
                        class_label=int(classes[j]),
                        satellite=ds.sat[row],
                        native_ir=ds.ground[row],
                        FDA_output_sha256=ref_rec["output_sha256"],
                    )
                    records.append(rec)
                count = sum(r["active"] for r in records)
                self.replacements += count
                self.stream.write(json.dumps({"call": self.calls, "epoch": self.epoch, "step": step, "records": records}, allow_nan=False) + "\n")
                self.stream.flush()
                if count and not self.saved:
                    np.savez(
                        self.out / "first_source_batch.npz",
                        native_IR=self.adapter.native[0].numpy(),
                        model_IR=self.adapter.alternate.numpy(),
                        native_SAT=self.adapter.native[1].numpy(),
                        FDA_SAT=s.numpy(),
                        ids=ids.numpy(),
                        classes=classes.numpy(),
                        epoch=self.epoch,
                        step=step,
                        rows=np.array([r["row"] for r in records]),
                    )
                    self.saved = True
                yield self.adapter.alternate, s, ids, classes

    def install():
        tr = old_install()
        tr.DACCitiesDataset = make_subset_dataset(tr.DACCitiesDataset, tr, resolver)
        return tr

    def factory(loader, torch, out_dir, stream):
        v = AuditedSubsetLoader(loader, torch, out_dir, stream)
        loaders.append(v)
        return v

    fda.install_historical = install
    fda.Loader = factory
    sys.argv = [str(FDA / "train_fda_pair.py"), *seed43_command(DATA, out)[2:]]
    complete = False
    try:
        fda.main()
        require(len(loaders) == 1 and loaders[0].replacements == EXPECTED_ELIGIBLE_EVENTS and loaders[0].saved,
                f"Expected {EXPECTED_ELIGIBLE_EVENTS} replacements, got {loaders[0].replacements if loaders else -1}")
        require(loaders[0].calls == STEPS and loaders[0].epoch == EPOCHS, "Incomplete training budget")
        complete = True
    finally:
        fda.install_historical, fda.Loader = old_install, old_loader
        for ldr in loaders:
            ldr.close()
        if out.exists():
            write_json(out / "source_receipt.json", {
                "arm": arm,
                "complete": complete,
                "epochs": loaders[0].epoch if loaders else 0,
                "batch_calls": loaders[0].calls if loaders else 0,
                "replacements": loaders[0].replacements if loaders else 0,
                "expected_replacements": EXPECTED_ELIGIBLE_EVENTS,
                "eligible_anchors": EXPECTED_ELIGIBLE_ANCHORS,
                "no_extra_neural_forwards": True,
                "native_FDA_donor_preserved": True,
                "native_input_matches_checked_before_forward": True,
                "design_sha256": sha(design_path),
            })


def evaluate_arm(arm: str, run: Path):
    _, summary, ordinary_log, _ = preflight()
    artifacts = run / "artifacts"
    receipt = json.loads((artifacts / "source_receipt.json").read_text(encoding="utf-8"))
    require(receipt["complete"] and receipt["replacements"] == EXPECTED_ELIGIBLE_EVENTS, "Training receipt incomplete")

    # Verify training log CFG & 40 epochs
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

    # Identify best matching epoch
    best_sha = sha(artifacts / "weights_best.pth")
    best_epochs = [e for e in range(5, 41, 5) if sha(artifacts / f"weights_e{e}.pth") == best_sha]

    result = {
        "scope": f"seed43_{arm}_matched_22anchor_432event_development_check",
        "arm": arm,
        "seed": SEED,
        "best_matching_epochs": best_epochs,
        "source_receipt": receipt,
        "reference_sha256": PINS[REFERENCE],
        "fly2_own_best_and_e40": fly2,
        "fly1_fixed_e40": fly1,
        "other_arm_fly2_own_best_and_e40": summary["fly2_own_best_and_e40"],
        "other_arm_fly1_fixed_e40": summary["fly1_fixed_e40"],
        "independent_final_test": False,
        "checkpoints": {name: sha(artifacts / name) for name in ("weights_best.pth", "weights_e40.pth")},
        "files": {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    write_json(output / "summary.json", result)
    print(f"{arm} full-gallery scores", json.dumps({"best_epochs": best_epochs, "fly2": fly2, "fly1": fly1}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--arm", choices=("subset22_exposure", "subset22_alt_native"))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        design, _, _ = build_design()
        out = STAGE / "design_subset22.json"
        write_json(out, design, overwrite=True)
        print(json.dumps({
            "status": "prepared",
            "eligible_anchors": design["eligible_anchors_count"],
            "eligible_events": design["eligible_events_count"],
            "unique_targets": len(design["target_file_sha256"]),
            "design_sha256": sha(out),
        }, indent=2), flush=True)
    else:
        require(args.arm and args.run, "--arm and --run are required")
        if args.action == "train":
            train_arm(args.arm, args.run.resolve())
        else:
            evaluate_arm(args.arm, args.run.resolve())

if __name__ == "__main__":
    main()
