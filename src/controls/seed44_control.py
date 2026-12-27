"""Matched seed-44 full 6-arm replication under the frozen FastSearch Ascend runtime.

Arms (all 40 epochs / 1,520 updates, batch 8, ConvNeXt-Base 384x384, seed=44):
  1. ordinary           : Paired FDA (beta=0.01, p=0.5), produces authoritative P44_fda_batches.jsonl
  2. strong_dac         : Native Strong DAC (no FDA, 0 replacements), audited against P44 ledger
  3. exposure           : 44-anchor full cross-sortie exposure + Paired FDA, audited against P44 ledger
  4. mask               : 44-anchor full cross-sortie exposure + Paired FDA + source-scoped DSA mask
  5. subset22_exposure  : 22 multi-view anchor cross-sortie exposure + Paired FDA
  6. subset22_alt_native: 22 multi-view anchor same-sortie alternative native view + Paired FDA
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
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
MASK_ORIG = PROJECT / "source_spatial_scope_20261028"
DATA = ROOT / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
MANIFEST = MASK_ORIG / "final_consumed_manifest.json"
INITIAL = Path.home() / ".cache/torch/hub/checkpoints/convnext_base_22k_1k_224.pth"

SEED, EPOCHS, BATCH, STEPS_PER_EPOCH = 44, 40, 8, 38
STEPS = EPOCHS * STEPS_PER_EPOCH
ALT_RULE = "FastSearch-seed43-alt-native-20261222"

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
    require(type(epoch) is int and type(row) is int and 1 <= epoch <= 40 and row >= 0, "Invalid epoch/row")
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
    orig_scope = EXPOSURE_ORIG / "scope.json"
    orig_qual = json.loads((EXPOSURE_ORIG / "cpu_qualification.json").read_text(encoding="utf-8"))
    require(orig_qual["passed"] and sha(orig_scope) == orig_qual["scope_sha256"], "Original exposure pool not authenticated")
    pins[orig_scope] = orig_qual["scope_sha256"]
    return pins


def make_seed44_command(old_command):
    def seed44_command(data, out):
        args = old_command(data, out)
        i = args.index("--seed") + 1
        require(args[i] == "42", "Unexpected base seed")
        args[i] = str(SEED)
        return args
    return seed44_command


def build_design_from_ordinary(ordinary_run: Path):
    pins = preflight()
    src_ledger = ordinary_run / "artifacts/fda_batches.jsonl"
    require(src_ledger.is_file(), f"Missing ordinary ledger: {src_ledger}")
    p44_ledger = STAGE / "P44_fda_batches.jsonl"
    if not p44_ledger.exists():
        shutil.copy2(src_ledger, p44_ledger)
    require(sha(p44_ledger) == sha(src_ledger), "P44 ledger copy mismatch")
    ledger = read_jsonl(p44_ledger)
    require(len(ledger) == STEPS, f"Incomplete P44 ledger: {len(ledger)}")

    orig_scope = json.loads((EXPOSURE_ORIG / "scope.json").read_text(encoding="utf-8"))
    full_mapping = {}
    file_hashes = {}
    old_paths = {f["path"]: f["sha256"] for row in orig_scope["selected"] for f in row["files"]}
    for sat, val in sorted(orig_scope["mapping"].items()):
        p = Path(val).resolve(strict=True)
        digest = sha(p)
        require(digest == old_paths[val], f"Mapped FLY1 bytes changed: {val}")
        full_mapping[sat] = str(p)
        file_hashes[str(p)] = digest
    require(len(full_mapping) == 44, "Expected 44 exposure anchors")

    rows = list(csv.reader((DATA / "splits/train-19zl.csv").open(encoding="utf-8")))
    require(len(rows) == 781, "Expected 781 FLY2 train rows")
    by_sat = defaultdict(list)
    for idx, r in enumerate(rows):
        by_sat[r[0]].append((idx, r[1]))

    eligible_anchors = []
    subset22_fly1_mapping = {}
    subset22_alt_native_mapping = {}
    for sat in sorted(full_mapping):
        views = sorted({g for _, g in by_sat[sat]})
        view_shas = {g: sha(DATA / g) for g in views}
        if len(views) >= 2:
            require(len(set(view_shas.values())) >= 2, f"Duplicate native view bytes at {sat}")
            eligible_anchors.append(sat)
            subset22_fly1_mapping[sat] = full_mapping[sat]
            for v in views:
                cands = [g for g in views if view_shas[g] != view_shas[v]]
                chosen = min(cands, key=lambda g: hashlib.sha256(f"{ALT_RULE}:{sat}:{v}:{g}".encode("ascii")).digest())
                abs_chosen = str((DATA / chosen).resolve(strict=True))
                subset22_alt_native_mapping[f"{sat}||{v}"] = abs_chosen
                file_hashes[abs_chosen] = view_shas[chosen]
    require(len(eligible_anchors) == 22, f"Expected 22 multi-view anchors, got {len(eligible_anchors)}")
    eligible_set = set(eligible_anchors)

    full_events, full_seen = 0, set()
    sub22_events, sub22_seen = 0, set()
    for idx, batch in enumerate(ledger):
        epoch, step = divmod(idx, STEPS_PER_EPOCH)
        require((batch["call"], batch["epoch"], batch["step"]) == (idx + 1, epoch + 1, step), "P44 schedule drift")
        require(len(batch["records"]) == BATCH and len({r["cell"] for r in batch["records"]}) == BATCH, "Batch shape drift")
        for rec in batch["records"]:
            sat, row, nat_ir = rec["satellite"], rec["row"], rec["ir"]
            require(rows[row][0] == sat and rows[row][1] == nat_ir, "Row/file mismatch in P44")
            if sat in full_mapping and source_active(batch["epoch"], row):
                full_events += 1
                full_seen.add(sat)
            if sat in eligible_set and source_active(batch["epoch"], row):
                sub22_events += 1
                sub22_seen.add(sat)
    require(full_seen == set(full_mapping), "Not all 44 exposure anchors visited in P44")
    require(sub22_seen == eligible_set, "Not all 22 subset anchors visited in P44")

    design = {
        "scope": "seed44_full_6arm_matched_replication",
        "seed": SEED,
        "ordinary_run": str(ordinary_run.resolve()),
        "p44_ledger": str(p44_ledger.resolve()),
        "p44_ledger_sha256": sha(p44_ledger),
        "alt_selection_rule": ALT_RULE,
        "full_anchors_count": 44,
        "expected_full_events": full_events,
        "eligible_anchors_count": 22,
        "expected_subset22_events": sub22_events,
        "eligible_anchors": eligible_anchors,
        "full_fly1_mapping": full_mapping,
        "subset22_fly1_mapping": subset22_fly1_mapping,
        "subset22_alt_native_mapping": subset22_alt_native_mapping,
        "target_file_sha256": file_hashes,
        "pins": {str(k): v for k, v in pins.items()},
    }
    out = STAGE / "design_seed44.json"
    write_json(out, design, overwrite=True)
    print(json.dumps({
        "status": "prepared_seed44",
        "expected_full_events": full_events,
        "expected_subset22_events": sub22_events,
        "p44_ledger_sha256": design["p44_ledger_sha256"],
        "design_sha256": sha(out),
    }, indent=2), flush=True)
    return design


def make_replacement_dataset(base, train, target_resolver):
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

    return ReplacementDataset


class NativeAudit:
    def __init__(self, loader, ledger, array_sha, stream):
        self.loader = loader
        self.ledger = ledger
        self.array_sha = array_sha
        self.stream = stream
        self.epoch = self.calls = 0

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
            require((current["call"], current["epoch"], current["step"]) == (count, self.epoch, step),
                    f"Native schedule drift at call {count}")
            native_s, native_q = s.numpy(), q.numpy()
            for position, (row, expected) in enumerate(zip(rows, current["records"])):
                native = {
                    "row": int(row), "satellite": ds.sat[row], "ir": ds.ground[row],
                    "cell": int(ids[position]), "source_sha256": self.array_sha(native_s[position]),
                    "donor_sha256": self.array_sha(native_q[position]),
                }
                require(native["cell"] == ds.cell[row] and int(labels[position]) == ds.cls[row]
                        and all(native[k] == expected[k] for k in native),
                        f"Native input drift at call {count}, pos {position}")
            self.calls = count
            self.stream.write(json.dumps({"call": count, "epoch": self.epoch, "step": step,
                                          "rows": [int(r) for r in rows]}) + "\n")
            self.stream.flush()
            yield batch


def train_arm(arm: str, run: Path):
    pins = preflight()
    sys.path[:0] = [str(MASK_ORIG), str(EXPOSURE_ORIG), str(FDA), str(PREP), str(ROOT)]
    import strong_dac_repeat
    import train_fda_pair as fda
    from run_source_scope_ascend import configure_runtime

    configure_runtime(fda)
    old_command = strong_dac_repeat.command
    strong_dac_repeat.command = make_seed44_command(old_command)
    out = run / "artifacts"

    if arm == "ordinary":
        write_json(run / "prefit.json", {
            "arm": arm, "seed": SEED, "fda_enabled": True, "replacements": 0,
            "pins": {str(k): v for k, v in pins.items()}, "python": sys.version,
        })
        sys.argv = [str(FDA / "train_fda_pair.py"), *strong_dac_repeat.command(DATA, out)[2:]]
        fda.main()
        return

    design_path = STAGE / "design_seed44.json"
    design = json.loads(design_path.read_text(encoding="utf-8"))
    require(design["seed"] == SEED, "Design seed mismatch")
    p44_path = Path(design["p44_ledger"])
    require(sha(p44_path) == design["p44_ledger_sha256"], "P44 ledger hash mismatch")
    ledger = read_jsonl(p44_path)

    if arm == "strong_dac":
        trainer = fda.install_historical()
        import train_branch_balanced_dsa as branch
        out.mkdir()
        args = strong_dac_repeat.command(DATA, out)[2:]
        sys.argv = [str(PREP / "train_branch_balanced_dsa.py"), *args]
        write_json(run / "prefit.json", {
            "arm": arm, "seed": SEED, "fda_enabled": False, "replacements": 0,
            "p44_ledger_sha256": design["p44_ledger_sha256"], "python": sys.version,
        })
        load_native = trainer.DataLoader
        backward_unscaled = trainer.backward_unscaled
        loaders, finite = [], []
        with (out / "native_calls.jsonl").open("x", encoding="utf-8") as nlog, \
                (out / "finite_calls.jsonl").open("x", encoding="utf-8") as flog:
            def loader(*a, **k):
                require(not loaders, "Unexpected second loader")
                v = NativeAudit(load_native(*a, **k), ledger, fda.array_sha, nlog)
                loaders.append(v)
                return v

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

            trainer.DataLoader = loader
            trainer.backward_unscaled = check_backward
            try:
                branch.main()
            finally:
                trainer.DataLoader = load_native
                trainer.backward_unscaled = backward_unscaled
        require(len(loaders) == 1 and loaders[0].epoch == EPOCHS and loaders[0].calls == len(finite) == STEPS,
                "Incomplete Strong DAC budget")
        write_json(out / "native_receipt.json", {
            "complete": True, "seed": SEED, "epochs": EPOCHS, "calls": STEPS,
            "native_rows_verified": STEPS * BATCH, "finite_calls_before_clip": len(finite),
            "fda_enabled": False, "input_replacements": 0, "masked_dsa_terms": 0,
        })
        return

    # Replacement arms: exposure, mask, subset22_exposure, subset22_alt_native
    for fpath, expected in design["target_file_sha256"].items():
        require(sha(Path(fpath)) == expected, f"Target file changed: {fpath}")

    if arm in ("exposure", "mask"):
        fmap = design["full_fly1_mapping"]
        resolver = lambda sat, ground: fmap.get(sat)
        expected_events = design["expected_full_events"]
        n_anchors = 44
    elif arm == "subset22_exposure":
        fmap = design["subset22_fly1_mapping"]
        resolver = lambda sat, ground: fmap.get(sat)
        expected_events = design["expected_subset22_events"]
        n_anchors = 22
    elif arm == "subset22_alt_native":
        amap = design["subset22_alt_native_mapping"]
        resolver = lambda sat, ground: amap.get(f"{sat}||{ground}")
        expected_events = design["expected_subset22_events"]
        n_anchors = 22
    else:
        raise ValueError(f"Unknown arm: {arm}")

    from source_control import NativeAdapter, array_sha
    from spatial import scoped_dsa

    old_install, old_loader = fda.install_historical, fda.Loader
    write_json(run / "prefit.json", {
        "arm": arm, "seed": SEED, "anchors": n_anchors,
        "expected_replacements": expected_events, "dsa_mask_enabled": (arm == "mask"),
        "design_sha256": sha(design_path), "python": sys.version,
    })

    loaders = []
    mask_state = dict(flags=None, calls=0, removed=0, stream=None)

    class AuditedLoader:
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
                    require(rec["replayed_rng_equal"] and rec["SAT_ids_unchanged"] and not rec["accelerator_RNG_used"], "Replay fail")
                    h_nat_ir = array_sha(q[j])
                    h_nat_sat = array_sha(s[j])
                    h_mod_ir = array_sha(self.adapter.alternate[j])
                    require(rec["native_IR_sha256"] == h_nat_ir == ref_rec["donor_sha256"], "Native IR donor drift")
                    require(rec["native_SAT_sha256"] == array_sha(self.adapter.native[1][j]) == ref_rec["source_sha256"], "Native SAT drift")
                    require(h_nat_sat == ref_rec["output_sha256"], "FDA output drift")
                    require(rec["model_IR_sha256"] == h_mod_ir and ((h_mod_ir != h_nat_ir) == active), "Model IR hash fail")
                    rec.update(cell=int(ids[j]), class_label=int(classes[j]), satellite=ds.sat[row],
                               native_ir=ds.ground[row], FDA_output_sha256=ref_rec["output_sha256"])
                    records.append(rec)
                count = sum(r["active"] for r in records)
                self.replacements += count
                self.stream.write(json.dumps({"call": self.calls, "epoch": self.epoch, "step": step, "records": records}, allow_nan=False) + "\n")
                self.stream.flush()
                if count and not self.saved:
                    np.savez(self.out / "first_source_batch.npz",
                             native_IR=self.adapter.native[0].numpy(), model_IR=self.adapter.alternate.numpy(),
                             native_SAT=self.adapter.native[1].numpy(), FDA_SAT=s.numpy(),
                             ids=ids.numpy(), classes=classes.numpy(), epoch=self.epoch, step=step,
                             rows=np.array([r["row"] for r in records]))
                    self.saved = True
                if arm == "mask":
                    require(mask_state["flags"] is None and mask_state["calls"] == self.calls - 1, "Mask state desync")
                    mask_state["flags"] = [bool(r["active"]) for r in records]
                yield self.adapter.alternate, s, ids, classes
                if arm == "mask":
                    require(mask_state["flags"] is None and mask_state["calls"] == self.calls, "Mask not consumed")

    def install():
        tr = old_install()
        tr.DACCitiesDataset = make_replacement_dataset(tr.DACCitiesDataset, tr, resolver)
        if arm == "mask":
            torch = tr.torch
            old_ctor = tr.DSA_loss

            class Scoped(torch.nn.Module):
                def __init__(self, *a, **k):
                    super().__init__()
                    self.original = old_ctor(*a, **k)

                def forward(self, x, y, scale):
                    flags = mask_state["flags"]
                    require(flags is not None and len(flags) == BATCH, "Missing mask flags")
                    ft = torch.tensor(flags, dtype=torch.bool, device=x.device)
                    value, details = scoped_dsa(torch, self.original, x, y, scale, ft, capture=False)
                    if mask_state["stream"] is None:
                        mask_state["stream"] = (out / "spatial_calls.jsonl").open("x", encoding="utf-8")
                    mask_state["stream"].write(json.dumps({
                        "call": mask_state["calls"] + 1, "foreign": flags, "removed": sum(flags),
                        "loss": float(value.detach().cpu()), "denominator": BATCH,
                        "cosine": details["per_pair_cosine"],
                    }, allow_nan=False) + "\n")
                    mask_state["stream"].flush()
                    mask_state["calls"] += 1
                    mask_state["removed"] += sum(flags)
                    mask_state["flags"] = None
                    return value

            tr.DSA_loss = Scoped
        return tr

    def factory(loader, torch, out_dir, stream):
        v = AuditedLoader(loader, torch, out_dir, stream)
        loaders.append(v)
        return v

    fda.install_historical = install
    fda.Loader = factory
    sys.argv = [str(FDA / "train_fda_pair.py"), *strong_dac_repeat.command(DATA, out)[2:]]
    complete = False
    try:
        fda.main()
        require(len(loaders) == 1 and loaders[0].replacements == expected_events and loaders[0].saved,
                f"Replacement mismatch: {loaders[0].replacements if loaders else -1} vs {expected_events}")
        require(loaders[0].calls == STEPS and loaders[0].epoch == EPOCHS, "Incomplete training budget")
        if arm == "mask":
            require(mask_state["calls"] == STEPS and mask_state["removed"] == expected_events,
                    f"Mask count mismatch: {mask_state['removed']} vs {expected_events}")
        complete = True
    finally:
        fda.install_historical, fda.Loader = old_install, old_loader
        for ldr in loaders:
            ldr.close()
        if mask_state["stream"] is not None:
            mask_state["stream"].close()
        if out.exists():
            write_json(out / "source_receipt.json", {
                "arm": arm, "seed": SEED, "complete": complete,
                "epochs": loaders[0].epoch if loaders else 0,
                "batch_calls": loaders[0].calls if loaders else 0,
                "replacements": loaders[0].replacements if loaders else 0,
                "expected_replacements": expected_events,
                "anchors": n_anchors,
                "dsa_mask_enabled": (arm == "mask"),
                "masked_dsa_terms": mask_state["removed"] if arm == "mask" else 0,
                "design_sha256": sha(design_path),
            })


def evaluate_arm(arm: str, run: Path):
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
    evaluator = shared.load_module(evaluator_path, f"_s44_{arm}_fly1")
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
        "scope": f"seed44_{arm}_matched_development_check",
        "arm": arm,
        "seed": SEED,
        "best_matching_epochs": best_epochs,
        "fly2_own_best_and_e40": fly2,
        "fly1_fixed_e40": fly1,
        "independent_final_test": False,
        "checkpoints": {name: sha(artifacts / name) for name in ("weights_best.pth", "weights_e40.pth")},
        "files": {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    write_json(output / "summary.json", result)
    print(f"seed44 {arm} full-gallery scores", json.dumps({"best_epochs": best_epochs, "fly2": fly2, "fly1": fly1}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "prepare_design", "train", "evaluate"))
    parser.add_argument("--arm", choices=("ordinary", "strong_dac", "exposure", "mask", "subset22_exposure", "subset22_alt_native"))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        pins = preflight()
        print(json.dumps({"status": "preflight_ok", "seed": SEED, "pins_checked": len(pins)}, indent=2), flush=True)
    elif args.action == "prepare_design":
        require(args.run is not None, "--run (ordinary run dir) is required")
        build_design_from_ordinary(args.run.resolve())
    else:
        require(args.arm and args.run, "--arm and --run are required")
        if args.action == "train":
            train_arm(args.arm, args.run.resolve())
        else:
            evaluate_arm(args.arm, args.run.resolve())


if __name__ == "__main__":
    main()
