import hashlib, json
from pathlib import Path

root = Path.home() / "红外光学跨模态"
runs = root / "cross_modal_retrieval/runs"
stage = root / ".transfer_20261220/sprint_stageA_trajectories_20261222"

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

ARM_DIRS = {
    "s43_strong_dac": runs / "seed43_strong_dac_20261221T154720Z_t6wFao",
    "s43_ordinary": runs / "seed43_ordinary_20261220T145855Z_tj13pG",
    "s43_exposure": runs / "seed43_exposure_20261220T130556Z_Gn0Vpq",
    "s43_mask": runs / "seed43_mask_20261220T140228Z_y3TYbG",
    "s43_random_mask": runs / "seed43_random_mask_20261221T103847Z_YKhk56",
    "s43_subset22_exposure": runs / "seed43_subset22_exposure_20261222T040508Z_xw6YNl",
    "s43_subset22_alt_native": runs / "seed43_subset22_alt_native_20261222T050607Z_elw7vM",
}
S42_MASK = runs / "source_spatial_scope_restart_20261220T114310Z_Gamq6f"

fly3_spec = {}
for name, rdir in ARM_DIRS.items():
    for ep in (5, 10, 15, 20, 25, 30, 35, 40):
        p = rdir / f"artifacts/weights_e{ep}.pth"
        assert p.is_file(), f"Missing {p}"
        fly3_spec[f"{name}_e{ep}"] = {"path": str(p), "sha256": sha(p), "policy": "trajectory", "epoch": ep}

for ep, pol in ((35, "fly2_selected"), (40, "fixed_e40")):
    p = S42_MASK / f"artifacts/weights_e{ep}.pth"
    assert p.is_file(), f"Missing {p}"
    fly3_spec[f"s42_mask_e{ep}"] = {"path": str(p), "sha256": sha(p), "policy": pol, "epoch": ep}

# Missing IR-VL328 milestone epochs (we already have e40 and best for all 4 core s43 arms)
irvl_missing = {
    "s43_strong_dac": (15, 25, 30),
    "s43_ordinary": (15, 30),
    "s43_exposure": (15, 25),
    "s43_subset22_exposure": (15, 25, 30),
}
irvl_spec = {}
for name, eps in irvl_missing.items():
    rdir = ARM_DIRS[name]
    for ep in eps:
        p = rdir / f"artifacts/weights_e{ep}.pth"
        assert p.is_file(), f"Missing {p}"
        irvl_spec[f"{name}_e{ep}"] = {"path": str(p), "sha256": sha(p), "policy": "trajectory", "epoch": ep}

for ep, pol in ((35, "fly2_selected"), (40, "fixed_e40")):
    p = S42_MASK / f"artifacts/weights_e{ep}.pth"
    irvl_spec[f"s42_mask_e{ep}"] = {"path": str(p), "sha256": sha(p), "policy": pol, "epoch": ep}

(stage / "fly3_stageA_spec.json").write_text(json.dumps(fly3_spec, indent=2) + "\n", encoding="utf-8")
(stage / "irvl_stageA_spec.json").write_text(json.dumps(irvl_spec, indent=2) + "\n", encoding="utf-8")
print(f"Built specs: FLY3={len(fly3_spec)} ckpts, IR-VL328={len(irvl_spec)} ckpts")
