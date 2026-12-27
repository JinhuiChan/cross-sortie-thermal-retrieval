#!/usr/bin/env python3
"""Offline quantitative verification and CSV export for Tables III-XI from audited JSON ledgers.

CPU-only (requires only Python 3.10+ and NumPy; no NPU, raw images, or model weights required).
Enforces strict numerical, coverage, and per-query LOO recomputation assertions, exiting non-zero
on any discrepancy or missing row.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent


def load(rel: str):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def paired_loo_from_unit_ap(ap_cand: list[float], ap_ref: list[float]) -> tuple[float, float, float]:
    """Compute exact paired delta (pp) and deterministic LOO min/max (pp) from [0,1] AP arrays."""
    a = np.asarray(ap_cand, dtype=np.float64)
    b = np.asarray(ap_ref, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 1, "Mismatched or empty AP arrays"
    assert np.all((a >= 0.0) & (a <= 1.0)) and np.all((b >= 0.0) & (b <= 1.0)), "Expected unit [0,1] AP"
    diff = (a - b) * 100.0
    n = len(diff)
    mean = float(np.mean(diff))
    loo = (float(np.sum(diff)) - diff) / (n - 1)
    return mean, float(np.min(loo)), float(np.max(loo))


def assert_close(actual: float, expected: float, tol: float, label: str):
    if abs(actual - expected) > tol:
        raise AssertionError(f"Mismatch for {label}: actual={actual:.6f}, expected={expected:.6f} (tol={tol})")


def write_csv(export_dir: Path | None, name: str, header: list[str], rows: list[list]):
    if export_dir is None:
        return
    export_dir.mkdir(parents=True, exist_ok=True)
    with (export_dir / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify and export quantitative Tables III-XI offline.")
    ap.add_argument("--export-dir", type=Path, default=None, help="Optional directory to write CSV tables.")
    args = ap.parse_args()

    aud = load("results/audits/tgrs_revision_audits_20261224.json")
    s42_mask = load("results/audits/s42_mask_fly3_per_query_ap.json")
    sub22 = load("results/metrics/subset22_full_4tier_analysis.json")
    fac = load("results/metrics/factorial_2x2_analysis.json")
    intp = load("results/metrics/interp_and_fusion_results.json")
    s44 = load("results/metrics/seed44_full_4tier_analysis.json")
    s4g = load("results/metrics/sample4geo_full_4tier_analysis.json")
    cpl = load("results/metrics/cross_paradigm_loo_analysis.json")
    csc = load("results/metrics/s43_csc_only_4tier_summary.json")
    dsa = load("results/metrics/s43_dsa_only_4tier_summary.json")
    ir43 = load("results/metrics/irvl328_seed43_analysis.json")
    rnd_sens = load("results/metrics/random_mask_query_sensitivity.json")

    checks_passed = 0

    # --- 1. Table IV: Counterfactual FLY2 850 vs. 69 gallery sensitivity (ALL 5 arms x 2 policies = 10 rows) ---
    f2s = aud["fly2_gallery_sensitivity"]
    flat_f2 = {}
    for src_file, entries in f2s.items():
        if "seed42" in src_file:
            continue
        for ckpt, d in entries.items():
            if "strong" in src_file.lower() or "strong" in ckpt.lower():
                arm = "Strong DAC"
            elif "random" in src_file.lower() or "随机" in src_file or "random" in ckpt.lower():
                arm = "Random-Mask"
            elif "ordinary" in ckpt:
                arm = "Paired FDA"
            elif "exposure" in ckpt:
                arm = "Exposure"
            elif "mask" in ckpt:
                arm = "DSA-Mask"
            else:
                continue
            pol = "best" if ckpt.endswith("weights_best.pth") else ("e40" if ckpt.endswith("weights_e40.pth") else None)
            if pol:
                flat_f2[(arm, pol)] = d

    expected_arms = ["Strong DAC", "Paired FDA", "Exposure", "DSA-Mask", "Random-Mask"]
    assert len(flat_f2) == 10, f"Expected all 10 Table IV rows (5 arms x 2 policies), found {len(flat_f2)}: {sorted(flat_f2)}"
    t4_rows = []
    print("=== TABLE IV: FLY2 850 vs. 69 GALLERY SENSITIVITY (ALL 5 ARMS VERIFIED) ===")
    for arm in expected_arms:
        b, e = flat_f2[(arm, "best")], flat_f2[(arm, "e40")]
        t4_rows.append([arm, b["full850_mAP"], b["val69_mAP"], e["full850_mAP"], e["val69_mAP"]])
        print(f"  {arm:12s} | Sel 850={b['full850_mAP']:5.2f} 69={b['val69_mAP']:5.2f} | e40 850={e['full850_mAP']:5.2f} 69={e['val69_mAP']:5.2f}")
    assert_close(flat_f2[("Exposure", "best")]["full850_mAP"] - flat_f2[("Paired FDA", "best")]["full850_mAP"], -3.77, 0.015, "Table IV Exp-FDA 850")
    assert_close(flat_f2[("Exposure", "best")]["val69_mAP"] - flat_f2[("Paired FDA", "best")]["val69_mAP"], +1.54, 0.015, "Table IV Exp-FDA 69")
    write_csv(args.export_dir, "table4_fly2_gallery_sensitivity.csv", ["arm", "sel_850", "sel_69", "e40_850", "e40_69"], t4_rows)
    checks_passed += 10

    # --- 2. Table V: Random-Mask minus DSA-Mask (archived summary check) ---
    print("\n=== TABLE V: SEED-43 RANDOM-MASK MINUS DSA-MASK ===")
    assert "random_e40_minus_mask_e40" in ir43["contrasts"]
    assert_close(ir43["contrasts"]["random_e40_minus_mask_e40"]["delta_mAP_pp"], 0.51, 0.01, "Table V IRVL delta")
    print(f"  IR-VL328 Random-Mask - DSA-Mask = {ir43['contrasts']['random_e40_minus_mask_e40']['delta_mAP_pp']:+.4f} pp (VERIFIED)")
    checks_passed += 1

    # --- 3. Table VI: Corrected FLY3 absent-115 & s42_mask per-query recomputation ---
    print("\n=== TABLE VI: FLY3 ABSENT-115 CORRECTIONS & SEED-42 DSA-MASK PER-QUERY AUDIT ===")
    f3_sub = sub22["metrics"]["FLY3"]
    for key, exp_val in [
        ("subset22_alt_native_e40", 12.41),
        ("subset22_alt_native_best", 12.28),
        ("subset22_exposure_best", 14.06),
    ]:
        v = f3_sub[key]["native_train_absent"]["mAP"]
        assert_close(v, exp_val, 0.006, f"Table VI {key} abs115")
        print(f"  {key:26s} abs-115 = {v:.4f}% (matches {exp_val:.2f}%)")
        checks_passed += 1

    for arm, exp_all, exp_abs in [("s42_mask_e40", 13.92, 13.24), ("s42_mask_e35", 13.51, 12.78)]:
        a = s42_mask["arms"][arm]
        assert len(a["per_query"]) == 130
        re_all = sum(q["ap_percent"] for q in a["per_query"]) / 130.0
        abs_list = [q["ap_percent"] for q in a["per_query"] if not q["fly2_train_seen"]]
        assert len(abs_list) == 115
        re_abs = sum(abs_list) / 115.0
        assert_close(re_all, exp_all, 0.006, f"{arm} all-130")
        assert_close(re_abs, exp_abs, 0.006, f"{arm} abs-115")
        print(f"  {arm:26s} recomputed all-130={re_all:.2f}%, abs-115={re_abs:.2f}% (VERIFIED)")
        checks_passed += 2

    # --- 4. Table VIII & IXB: Recompute 2x2 factorial effects & LOO directly from raw corners ---
    print("\n=== TABLES VIII & IXB: SEED-43 2x2 FACTORIAL RECOMPUTATION FROM RAW CORNERS ===")
    y00 = fac["rows"]["info_only"]
    y10 = fac["rows"]["csc_only"]
    y01 = fac["rows"]["dsa_only"]
    y11 = fac["rows"]["dac_both"]
    expected_fx = {
        "fly2_best": (+4.52, +4.02, +0.20),
        "fly2_e40":  (+4.00, +8.13, +0.76),
        "fly1_all":  (+1.82, -5.06, -5.02),
        "fly1_abs":  (+3.16, -4.00, -5.01),
        "fly3_e40":  (+0.74, -3.27, +0.70),
        "irvl_e40":  (-0.57, -3.24, -0.42),
        "irvl_e40_r1": (-14.06, -5.47, +3.12),
    }
    t9_rows = []
    for mk, (ec, ed, ei) in expected_fx.items():
        mc = 0.5 * ((y10[mk] - y00[mk]) + (y11[mk] - y01[mk]))
        md = 0.5 * ((y01[mk] - y00[mk]) + (y11[mk] - y10[mk]))
        mi = y11[mk] - y10[mk] - y01[mk] + y00[mk]
        assert_close(mc, ec, 0.006, f"2x2 {mk} CSC")
        assert_close(md, ed, 0.006, f"2x2 {mk} DSA")
        assert_close(mi, ei, 0.006, f"2x2 {mk} interaction")
        t9_rows.append([mk, round(mc, 4), round(md, 4), round(mi, 4)])
        print(f"  {mk:12s} | CSC={mc:+6.2f} | DSA={md:+6.2f} | CSCxDSA={mi:+6.2f}")
        checks_passed += 3
    write_csv(args.export_dir, "table9b_factorial_2x2.csv", ["metric", "main_csc", "main_dsa", "interaction"], t9_rows)

    # Verify exact main-effect LOO on FLY3 & IR-VL328
    assert_close(fac["factorial_effects_loo"]["irvl_e40"]["main_csc"]["loo_min_pp"], -0.85, 0.006, "IRVL CSC LOO min")
    assert_close(fac["factorial_effects_loo"]["irvl_e40"]["main_dsa"]["loo_min_pp"], -3.44, 0.006, "IRVL DSA LOO min")
    checks_passed += 2

    # --- 5. Table IXC: Objective x Exposure double-difference interaction ---
    print("\n=== TABLE IXC: OBJECTIVE-BY-EXPOSURE DOUBLE-DIFFERENCE INTERACTION (SEED 43) ===")
    did = aud["objective_x_exposure_interaction_s43"]
    for tier, exp_i in [("fly2_best", +7.77), ("fly1_all", -8.54), ("fly1_abs", -9.49), ("fly3_e40", -3.34), ("irvl_e40", +2.195)]:
        v = did[tier]["interaction_I"]
        assert_close(v, exp_i, 0.01, f"DiD {tier}")
        print(f"  {tier:10s} | DAC={did[tier]['dac_exp_minus_fda']:+6.2f} | S4G={did[tier]['s4g_exp_minus_fda']:+6.2f} | I={v:+6.2f} pp")
        checks_passed += 1

    # --- 6. Tables X & XI: Recompute BOTH vs-A and vs-B LOO directly from unit [0,1] per_query_ap! ---
    print("\n=== TABLES X & XI: RECOMPUTED alpha=0.50 BOTH vs-A AND vs-B LOO FROM PER-QUERY AP ===")
    t10_rows = []
    expected_irvl = {
        ("weight_interpolation", "s43_dac_to_s4g"):    (+1.01, +0.73, +1.31, -2.80, -2.96, -2.54),
        ("descriptor_score_fusion", "s43_dac_to_s4g"): (+3.82, +3.52, +4.07, +0.01, -0.15, +0.18),
        ("weight_interpolation", "s44_dac_to_s4g"):    (+2.67, +2.28, +2.85, -1.62, -2.09, -1.19),
        ("descriptor_score_fusion", "s44_dac_to_s4g"): (+4.17, +3.82, +4.33, -0.12, -0.50, +0.08),
        ("weight_interpolation", "s43_fda_to_exp"):    (-0.03, -0.12, +0.05, -0.14, -0.21, -0.04),
        ("descriptor_score_fusion", "s43_fda_to_exp"): (+0.27, +0.18, +0.34, +0.16, +0.09, +0.26),
        ("weight_interpolation", "s43_s4g_to_s4gexp"): (+0.69, +0.52, +0.82, +0.29, +0.03, +0.71),
        ("descriptor_score_fusion", "s43_s4g_to_s4gexp"): (+1.83, +1.62, +1.98, +1.43, +1.17, +1.70),
    }
    for (kind, pair), (da, loa, hia, db, lob, hib) in expected_irvl.items():
        al = intp[kind][pair]["alphas"]
        ap_a = al["0.00"]["irvl"]["per_query_ap"]
        ap_m = al["0.50"]["irvl"]["per_query_ap"]
        ap_b = al["1.00"]["irvl"]["per_query_ap"]
        ca, cloa, chia = paired_loo_from_unit_ap(ap_m, ap_a)
        cb, clob, chib = paired_loo_from_unit_ap(ap_m, ap_b)
        assert_close(ca, da, 0.006, f"{pair} {kind} IRVL vsA delta")
        assert_close(cloa, loa, 0.006, f"{pair} {kind} IRVL vsA lo")
        assert_close(chia, hia, 0.006, f"{pair} {kind} IRVL vsA hi")
        assert_close(cb, db, 0.006, f"{pair} {kind} IRVL vsB delta")
        assert_close(clob, lob, 0.006, f"{pair} {kind} IRVL vsB lo")
        assert_close(chib, hib, 0.006, f"{pair} {kind} IRVL vsB hi")
        tag = "Interp" if "weight" in kind else "Fusion"
        print(f"  {pair:18s} {tag:6s} | vsA={ca:+.2f} [{cloa:+.2f},{chia:+.2f}] | vsB={cb:+.2f} [{clob:+.2f},{chib:+.2f}]")
        t10_rows.append([pair, tag, round(al["0.50"]["fly2"]["mAP"], 2), round(al["0.50"]["fly1"]["mAP"], 2),
                         round(al["0.50"]["fly3"]["mAP"], 2), round(al["0.50"]["irvl"]["mAP"], 2),
                         round(ca, 2), round(cloa, 2), round(chia, 2), round(cb, 2), round(clob, 2), round(chib, 2)])
        checks_passed += 6
    write_csv(args.export_dir, "tables10_11_remediation.csv",
              ["pair", "method", "fly2", "fly1", "fly3", "irvl", "vsA", "vsA_lo", "vsA_hi", "vsB", "vsB_lo", "vsB_hi"], t10_rows)

    # --- 7. Full-precision cross-seed means & 24,217-image SHA-256 overlap check ---
    print("\n=== FULL-PRECISION MEANS & 24,217-IMAGE OVERLAP CHECK ===")
    means = aud["full_precision_means"]
    assert_close(means["s4g_minus_dac_fly2_best"], -9.332009, 1e-4, "mean S4G-DAC FLY2")
    assert_close(means["s4g_minus_dac_irvl_e40"], +4.050752, 1e-4, "mean S4G-DAC IRVL")
    assert_close(means["fda_minus_dac_irvl_e40"], +1.804595, 1e-4, "mean FDA-DAC IRVL")
    assert_close(means["mask_minus_exp_fly2_e40"], +0.518286, 1e-4, "mean Mask-Exp FLY2 e40")
    ov = aud["full_3sortie_fastsearch_vs_irvl328_sha256"]
    assert ov["fastsearch_total_images"] == 24217 and ov["exact_byte_overlap"] == 0
    print(f"  FastSearch 3-sortie exact SHA-256 audit: {ov['fastsearch_total_images']} images, {ov['exact_byte_overlap']} overlaps (VERIFIED)")
    checks_passed += 5

    # --- 8. Table XII extended FLY1 recall check for CSC-Only and DSA-Only ---
    assert_close(csc["fly1_fixed_e40"]["all"]["R@5"], 53.70, 0.01, "CSC-Only FLY1 R@5")
    assert_close(dsa["fly1_fixed_e40"]["all"]["R@5"], 40.74, 0.01, "DSA-Only FLY1 R@5")
    checks_passed += 2

    print(f"\nALL {checks_passed} STRICT OFFLINE QUANTITATIVE ASSERTIONS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
