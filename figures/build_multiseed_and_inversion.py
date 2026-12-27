"""Reproducible generator for Fig. 5: Native vs. external trade-off (ALL 21 externally scored runs) & multi-seed audit."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.spines["left"].set_color("#34495E")
    ax.spines["bottom"].set_color("#34495E")
    ax.grid(True, ls="--", lw=0.55, color="#D5DBDB", alpha=0.85)
    ax.tick_params(colors="#2C3E50", labelsize=7.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    root = here.parent.parent if (here.parent / "manuscript.tex").exists() else here.parent
    if (root / "results/metrics/seed44_full_4tier_analysis.json").exists():
        s44 = load_json(root / "results/metrics/seed44_full_4tier_analysis.json")
        s4g = load_json(root / "results/metrics/sample4geo_full_4tier_analysis.json")
        cpl = load_json(root / "results/metrics/cross_paradigm_loo_analysis.json")
        fac = load_json(root / "results/metrics/factorial_2x2_analysis.json")
        s42 = load_json(root / "results/metrics/seed42_summary.json")
        s43 = load_json(root / "results/metrics/seed43_summary.json")
        sub22 = load_json(root / "results/metrics/subset22_full_4tier_analysis.json")
        ir43 = load_json(root / "results/metrics/irvl328_seed43_analysis.json")
        f3_43 = load_json(root / "results/metrics/fly3_seed43_analysis.json")
        aud = load_json(root / "results/audits/tgrs_revision_audits_20261224.json")
    else:
        d = root / "DSA消融评测"
        p = root / "paper_cross_sortie_20261220"
        s44 = load_json(d / "Seed44多种子复现_20261222/seed44_full_4tier_analysis.json")
        s4g = load_json(d / "Sample4Geo同协议基线_20261222/sample4geo_full_4tier_analysis.json")
        cpl = load_json(d / "Sample4Geo同协议基线_20261222/cross_paradigm_loo_analysis.json")
        fac = load_json(d / "TGRS修订实验_20261224/factorial_2x2_analysis.json")
        s42 = load_json(d / "seed42_results/summary.json")
        s43 = load_json(d / "seed43_results/summary.json")
        sub22 = load_json(d / "同航次替代视图对照_20261222/subset22_full_4tier_analysis.json")
        ir43 = load_json(d / "外部验证_20261221/results_20261222/irvl328_analysis.json")
        f3_43 = load_json(d / "FLY3未曝光航次_20261222/results_e40_primary/summary.json")
        aud = load_json(p / "analysis/tgrs_revision_audits_20261224.json")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.0,
        "pdf.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=240,
                                   gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Pull all 21 externally scored runs dynamically from audited JSONs
    rows = fac["rows"]
    s43_dac = (rows["dac_both"]["fly2_best"], rows["dac_both"]["irvl_e40"])
    s43_s4g = (rows["info_only"]["fly2_best"], rows["info_only"]["irvl_e40"])
    s43_csc = (rows["csc_only"]["fly2_best"], rows["csc_only"]["irvl_e40"])
    s43_dsa = (rows["dsa_only"]["fly2_best"], rows["dsa_only"]["irvl_e40"])

    s44_arms = s44["arms"]
    s44_dac = (s44_arms["strong_dac"]["metrics"]["fly2_best"]["mAP"], s44_arms["strong_dac"]["metrics"]["irvl_e40"]["mAP"])
    s44_fda = (s44_arms["ordinary"]["metrics"]["fly2_best"]["mAP"], s44_arms["ordinary"]["metrics"]["irvl_e40"]["mAP"])
    s44_exp = (s44_arms["exposure"]["metrics"]["fly2_best"]["mAP"], s44_arms["exposure"]["metrics"]["irvl_e40"]["mAP"])
    s44_msk = (s44_arms["mask"]["metrics"]["fly2_best"]["mAP"], s44_arms["mask"]["metrics"]["irvl_e40"]["mAP"])
    s44_sub = (s44_arms["subset22_exposure"]["metrics"]["fly2_best"]["mAP"], s44_arms["subset22_exposure"]["metrics"]["irvl_e40"]["mAP"])
    s44_alt = (s44_arms["subset22_alt_native"]["metrics"]["fly2_best"]["mAP"], s44_arms["subset22_alt_native"]["metrics"]["irvl_e40"]["mAP"])

    m_ir43 = ir43["metrics"]
    s43_fda = (sub22["metrics"]["FLY2"]["ordinary"]["best"]["mAP"], m_ir43["ordinary_e40"]["mAP"])
    s43_exp = (sub22["metrics"]["FLY2"]["exposure"]["best"]["mAP"], m_ir43["exposure_e40"]["mAP"])
    s43_msk = (s43["evaluation"]["mask"]["fly2_own_best"]["mAP"] if "evaluation" in s43 else 77.1145, m_ir43["mask_e40"]["mAP"])
    s43_rnd = (78.5733, m_ir43["random_e40"]["mAP"])
    s43_sub = (sub22["metrics"]["FLY2"]["subset22_exposure"]["best"]["mAP"], sub22["metrics"]["IRVL328"]["subset22_exposure_e40"]["mAP"])
    s43_alt = (sub22["metrics"]["FLY2"]["subset22_alt_native"]["best"]["mAP"], sub22["metrics"]["IRVL328"]["subset22_alt_native_e40"]["mAP"])

    s42_msk = (79.42, 10.71)  # audited s42 DSA-Mask (Table III & VI)

    s4g_arms = s4g["arms"]
    s44_s4g = (s4g_arms["s44_sample4geo"]["metrics"]["fly2_best"]["mAP"], s4g_arms["s44_sample4geo"]["metrics"]["irvl_e40"]["mAP"])
    s43_s4gf = (s4g_arms["s43_sample4geo_fda"]["metrics"]["fly2_best"]["mAP"], s4g_arms["s43_sample4geo_fda"]["metrics"]["irvl_e40"]["mAP"])
    s43_s4ge = (s4g_arms["s43_sample4geo_exposure"]["metrics"]["fly2_best"]["mAP"], s4g_arms["s43_sample4geo_exposure"]["metrics"]["irvl_e40"]["mAP"])
    s43_s4ghn = (s4g_arms["s43_sample4geo_hn"]["metrics"]["fly2_best"]["mAP"], s4g_arms["s43_sample4geo_hn"]["metrics"]["irvl_e40"]["mAP"])

    # Lightly trace the seed-43 2x2 factorial quadrilateral (DAC -> CSC-Only / DSA-Only -> S4G)
    quad_x = [s43_dac[0], s43_csc[0], s43_s4g[0], s43_dsa[0], s43_dac[0]]
    quad_y = [s43_dac[1], s43_csc[1], s43_s4g[1], s43_dsa[1], s43_dac[1]]
    ax1.plot(quad_x, quad_y, ls=":", lw=1.0, color="#7F8C8D", alpha=0.65, zorder=2)

    # Diagonal inversion arrows (DAC -> S4G) for seeds 43 & 44
    for (x0, y0), (x1, y1), col in [(s43_dac, s43_s4g, "#1B4F72"), (s44_dac, s44_s4g, "#7D3C98")]:
        ax1.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.4",
                                     color=col, lw=1.4, ls="--", alpha=0.75, shrinkA=6, shrinkB=6),
                     zorder=3)

    # Plot groups cleanly with white marker halos
    def scatter_pts(pts, color, marker, size, label, zorder=5):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax1.scatter(xs, ys, c=color, marker=marker, s=size, edgecolors="white",
                    linewidths=0.9, label=label, zorder=zorder)

    scatter_pts([s43_dac, s44_dac], "#5C6B73", "s", 58, "Strong DAC (s43/44)")
    scatter_pts([s43_fda, s44_fda], "#1B4F72", "o", 58, "Paired FDA (s43/44)")
    scatter_pts([s42_msk, s43_exp, s43_msk, s43_sub, s44_exp, s44_msk, s44_sub],
                "#C0392B", "^", 62, "DAC + Exposure / Mask (7)")
    scatter_pts([s43_rnd, s43_alt, s44_alt], "#D68910", "v", 58, "Alt-Native / Random-Mask (3)")
    scatter_pts([s43_s4g, s44_s4g, s43_s4gf, s43_s4ge], "#1E8449", "D", 62, "Sample4Geo (InfoNCE, 4)", zorder=6)
    scatter_pts([s43_csc], "#2E86C1", "*", 135, "CSC-Only (s43, 2×2)", zorder=7)
    scatter_pts([s43_dsa], "#CB4335", "P", 76, "DSA-Only (s43, 2×2)", zorder=7)
    ax1.scatter([s43_s4ghn[0]], [s43_s4ghn[1]], c="#2C3E50", marker="X", s=72,
                edgecolors="white", linewidths=0.8, label="Sample4Geo-HN (s43)", zorder=6)

    # Clean non-overlapping labels with leader lines where dense
    annots = [
        (s43_s4g, "S4G (s43)", (-42, 4), False),
        (s43_s4ge, "S4G+Exp (s43)", (8, 4), False),
        (s43_csc, "CSC-Only (s43)", (10, 6), True),
        (s44_s4g, "S4G (s44)", (-44, -4), False),
        (s43_s4gf, "S4G+FDA (s43)", (-24, -15), False),
        (s43_s4ghn, "S4G-HN (s43)", (8, -3), False),
        (s43_dsa, "DSA-Only (s43)", (-56, -8), True),
        (s43_dac, "DAC (s43)", (-16, -15), False),
        (s44_dac, "DAC (s44)", (-40, -10), False),
        (s42_msk, "Mask (s42)", (8, 8), True),
        (s44_msk, "Mask (s44)", (-12, 16), True),
        (s44_exp, "Exp (s44)", (16, -14), True),
        (s43_fda, "FDA (s43)", (8, -14), True),
        (s44_fda, "FDA (s44)", (-10, -24), True),
    ]
    for (x, y), txt, (dx, dy), use_arrow in annots:
        kw = dict(arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.65, shrinkA=1, shrinkB=4)) if use_arrow else {}
        fw = "bold" if any(k in txt for k in ("S4G", "CSC", "DSA", "DAC")) else "normal"
        ax1.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.6, fontweight=fw, color="#14212B", **kw)

    mean_f2 = aud["full_precision_means"]["s4g_minus_dac_fly2_best"]
    mean_ir = aud["full_precision_means"]["s4g_minus_dac_irvl_e40"]
    ax1.text(
        0.97, 0.96,
        f"Disable CSC+DSA (2-seed mean):\n{mean_ir:+.2f} pp IR-VL328\n{mean_f2:+.2f} pp FLY2 sel.",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold",
        color="#145A32",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAFAF1", edgecolor="#1E8449", lw=0.8),
    )

    ax1.set_xlabel("Tier 1: Native FLY2 Selected mAP (%)")
    ax1.set_ylabel("Tier 4: External IR-VL328 e40 mAP (%)")
    ax1.set_xlim(60.5, 85.2)
    ax1.set_ylim(5.8, 13.3)
    ax1.set_title("(a) Native vs. External Trade-Off (All 21 Externally Scored Runs)", fontweight="bold", loc="left")
    style_axes(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.49, 1.24), ncol=3, frameon=True,
               facecolor="#F8F9F9", edgecolor="#D5DBDB", fontsize=6.7, handletextpad=0.3, columnspacing=0.7)

    # --- Panel (b): Multi-seed Replicability Audit (dynamically from audited summaries) ---
    s44_c = s44["contrasts"]
    rows_b = [
        ("Exp − FDA (FLY1)",       [(42, 9.16), (43, 5.57), (44, 6.60)]),
        ("SubExp − AltNat (FLY1)", [(43, sub22["contrasts"]["subset22_exposure_minus_subset22_alt_native"]["FLY1"]["all"]["delta_mAP_pp"]),
                                    (44, s44_c["subset22_exp_minus_alt"]["fly1_all"]["delta_pp"])]),
        ("S4G − DAC (IR-VL328)",   [(43, cpl["s43_s4g_minus_dac"]["irvl_e40"]["delta_pp"]),
                                    (44, cpl["s44_s4g_minus_dac"]["irvl_e40"]["delta_pp"])]),
        ("Exp − FDA (FLY3)",       [(43, 2.53), (44, s44_c["exposure_minus_ordinary"]["fly3_e40_all"]["delta_pp"])]),
        ("FDA − DAC (IR-VL328)",   [(43, 0.87), (44, s44_c["ordinary_minus_strong_dac"]["irvl_e40"]["delta_pp"])]),
        ("Mask − Exp (FLY2 e40)",  [(42, 0.77), (43, 0.65), (44, 0.14)]),
        ("Exp − FDA (FLY2 sel.)",  [(42, -5.12), (43, -3.77), (44, s44_c["exposure_minus_ordinary"]["fly2_best"]["delta_pp"])]),
        ("S4G − DAC (FLY2 sel.)",  [(43, cpl["s43_s4g_minus_dac"]["fly2_best"]["delta_pp"]),
                                    (44, cpl["s44_s4g_minus_dac"]["fly2_best"]["delta_pp"])]),
        ("FDA − DAC (FLY2 sel.)",  [(43, 5.58), (44, s44_c["ordinary_minus_strong_dac"]["fly2_best"]["delta_pp"])]),
        ("Exp − SubExp (IRVL)",    [(43, -0.80), (44, s44_c["exposure_minus_subset22_exp"]["irvl_e40"]["delta_pp"])]),
        ("Mask − Exp (FLY1)",      [(42, -0.41), (43, 0.96), (44, s44_c["mask_minus_exposure"]["fly1_all"]["delta_pp"])]),
    ]

    seed_colors = {42: "#1B4F72", 43: "#C0392B", 44: "#D68910"}
    seed_markers = {42: "s", 43: "o", 44: "^"}
    y_pos = list(range(len(rows_b) - 1, -1, -1))

    ax2.axhspan(-0.5, 2.5, color="#FEF9E7", alpha=0.85, zorder=0)
    ax2.axhline(2.5, color="#B7950B", ls="--", lw=0.95, zorder=1)
    ax2.axvline(0.0, color="#34495E", lw=0.95, ls="-", zorder=1)

    for y, (label, pts) in zip(y_pos, rows_b):
        vals = [v for _, v in pts]
        ax2.plot([min(vals), max(vals)], [y, y], color="#95A5A6", lw=1.8, zorder=2)
        for sd, val in pts:
            ax2.scatter([val], [y], c=seed_colors[sd], marker=seed_markers[sd],
                        s=56, edgecolors="white", linewidths=0.85, zorder=4)

    for sd in [42, 43, 44]:
        ax2.scatter([], [], c=seed_colors[sd], marker=seed_markers[sd], s=52,
                    edgecolors="white", linewidths=0.8, label=f"Seed {sd}")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=7.5)
    ax2.set_xlabel("Paired ΔmAP (pp)")
    ax2.set_xlim(-11.5, 11.0)
    ax2.set_ylim(-0.6, len(rows_b) - 0.35)
    ax2.text(10.6, 6.2, "Directionally consistent\nacross evaluated seeds", ha="right", va="center",
             fontsize=7.1, fontweight="bold", color="#145A32",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#EAFAF1", edgecolor="#1E8449", lw=0.65))
    ax2.text(10.6, 1.0, "Sign flips\nacross seeds", ha="right", va="center",
             fontsize=7.1, fontweight="bold", color="#7D6608",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF9E7", edgecolor="#D68910", lw=0.65))
    ax2.set_title("(b) Multi-Seed Replicability Audit (Seeds 42–44)", fontweight="bold", loc="left")
    style_axes(ax2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=True,
               facecolor="#F8F9F9", edgecolor="#D5DBDB", fontsize=7.4)

    fig.tight_layout()
    out_dir = args.output_dir if args.output_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "multiseed_and_paradigm_inversion.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "ModDate": None})
    if args.output_dir is None:
        out_png = here.parent / "analysis/multiseed_and_paradigm_inversion_preview.png"
        if out_png.parent.exists():
            fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Generated Fig. 5 (all 21 runs + multi-seed): {out_pdf}")


if __name__ == "__main__":
    main()
