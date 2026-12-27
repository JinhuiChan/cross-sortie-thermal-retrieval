"""Reproducible generator for Fig. 6: Seed-43 2x2 CSC/DSA main effects (with LOO whiskers) & training-free Pareto fusion."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_data(root: Path):
    if (root / "results/metrics/factorial_2x2_analysis.json").exists():
        fac = json.loads((root / "results/metrics/factorial_2x2_analysis.json").read_text(encoding="utf-8"))
        inf = json.loads((root / "results/metrics/interp_and_fusion_results.json").read_text(encoding="utf-8"))
    else:
        t = root / "DSA消融评测/TGRS修订实验_20261224"
        fac = json.loads((t / "factorial_2x2_analysis.json").read_text(encoding="utf-8"))
        inf = json.loads((t / "interp_and_fusion_results.json").read_text(encoding="utf-8"))
    return fac, inf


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
    fac, inf = load_data(root)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.0,
        "pdf.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.25), dpi=240,
                                   gridspec_kw={"width_ratios": [1.04, 1.06]})

    # --- Panel (a): 2x2 factorial main effects (CSC vs DSA) + exact LOO whiskers on FLY3 & IRVL ---
    eff = fac["factorial_effects"]
    eff_loo = fac.get("factorial_effects_loo", {})
    metrics = [
        ("fly2_best",   "Tier 1\nFLY2 sel."),
        ("fly2_e40",    "Tier 1\nFLY2 e40"),
        ("fly1_all",    "Tier 2\nFLY1 mAP"),
        ("fly3_e40",    "Tier 3\nFLY3 mAP"),
        ("irvl_e40",    "Tier 4\nIRVL mAP"),
        ("irvl_e40_r1", "Tier 4\nIRVL R@1"),
    ]
    x = np.arange(len(metrics))
    w = 0.35
    csc_vals = [eff[k]["main_csc"] for k, _ in metrics]
    dsa_vals = [eff[k]["main_dsa"] for k, _ in metrics]

    b1 = ax1.bar(x - w / 2, csc_vals, width=w, label="CSC main effect (λ=0.1)",
                 color="#2E86C1", edgecolor="white", linewidth=0.7, zorder=3)
    b2 = ax1.bar(x + w / 2, dsa_vals, width=w, label="DSA main effect (λ=0.6)",
                 color="#C0392B", edgecolor="white", linewidth=0.7, zorder=3)
    ax1.axhline(0.0, color="#2C3E50", lw=0.95, zorder=4)

    # Plot exact main-effect LOO error bars on FLY3 and IRVL
    for idx, (mkey, _) in enumerate(metrics):
        if mkey in eff_loo:
            for offset, fkey in [(-w / 2, "main_csc"), (w / 2, "main_dsa")]:
                d = eff_loo[mkey][fkey]
                val = d["delta_pp"]
                lo = max(0.0, val - d["loo_min_pp"])
                hi = max(0.0, d["loo_max_pp"] - val)
                ax1.errorbar(idx + offset, val, yerr=[[lo], [hi]], fmt="none",
                             ecolor="#14212B", elinewidth=1.25, capsize=2.8, zorder=6)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = 0.55 if v >= 0 else -0.65
            ax1.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.2f}",
                     ha="center", va=va, fontsize=6.5, fontweight="bold", color="#14212B")

    # Explicitly call out strong non-additive interaction on FLY1 (Codex P0-4)
    inter_f1 = eff["fly1_all"]["interaction"]
    ax1.annotate(
        f"Non-additive FLY1:\nCSC×DSA = {inter_f1:+.2f} pp",
        xy=(2 + w / 2, dsa_vals[2]), xytext=(2.15, -11.5),
        fontsize=6.8, fontweight="bold", color="#7D3C98",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5EEF8", edgecolor="#7D3C98", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#7D3C98", lw=0.9),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=7.5)
    ax1.set_ylabel("2×2 Factorial Marginal Main Effect (pp)")
    ax1.set_ylim(-16.8, 10.6)
    ax1.set_title("(a) Seed-43 2×2 Factor Decomposition: CSC vs. DSA", fontweight="bold", loc="left")
    style_axes(ax1)
    ax1.legend(loc="lower left", frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB", fontsize=7.3)

    # --- Panel (b): Training-free Pareto curves (Weight Interp vs Score Fusion) ---
    alphas = ["0.00", "0.25", "0.50", "0.75", "1.00"]

    def extract_xy(kind, pair):
        d = inf[kind][pair]["alphas"]
        return [d[a]["fly2"]["mAP"] for a in alphas], [d[a]["irvl"]["mAP"] for a in alphas]

    # Subtle shaded Pareto compromise target quadrant
    ax2.axvspan(71.0, 82.5, ymin=0.58, ymax=0.98, color="#EAFAF1", alpha=0.55, zorder=0)
    ax2.text(82.1, 13.05, "Favorable\ncompromise zone", ha="right", va="top",
             fontsize=6.7, color="#145A32", style="italic")

    curves = [
        ("weight_interpolation", "s43_dac_to_s4g", "s43 Weight Interp.", "#1B4F72", "--", "o"),
        ("descriptor_score_fusion", "s43_dac_to_s4g", "s43 Score Fusion", "#1B4F72", "-", "s"),
        ("weight_interpolation", "s44_dac_to_s4g", "s44 Weight Interp.", "#C0392B", "--", "^"),
        ("descriptor_score_fusion", "s44_dac_to_s4g", "s44 Score Fusion", "#C0392B", "-", "D"),
    ]
    for kind, pair, label, color, ls, mk in curves:
        xs, ys = extract_xy(kind, pair)
        lw = 2.05 if ls == "-" else 1.45
        alpha_l = 0.96 if ls == "-" else 0.72
        ax2.plot(xs, ys, ls=ls, color=color, marker=mk, markersize=5.4, lw=lw, alpha=alpha_l,
                 markeredgecolor="white", markeredgewidth=0.75, label=label, zorder=4)
        # Highlight equal-weight alpha=0.50 primary reporting point with gold star
        ax2.scatter([xs[2]], [ys[2]], marker="*", s=165, c="#F1C40F",
                    edgecolors="#14212B", linewidths=0.85, zorder=7)

    ax2.scatter([], [], marker="*", s=110, c="#F1C40F", edgecolors="#14212B", linewidths=0.8,
                label="Equal-weight α=0.50")

    # Clean endpoint and fusion badges
    x43, y43 = extract_xy("descriptor_score_fusion", "s43_dac_to_s4g")
    x44, y44 = extract_xy("descriptor_score_fusion", "s44_dac_to_s4g")
    ax2.annotate("DAC (s43)", (x43[0], y43[0]), xytext=(-6, -15), textcoords="offset points",
                 fontsize=7.0, color="#1B4F72", fontweight="bold")
    ax2.annotate("S4G (s43)", (x43[4], y43[4]), xytext=(-4, -15), textcoords="offset points",
                 fontsize=7.0, color="#1B4F72", fontweight="bold")
    ax2.annotate(f"Fusion α=0.50 (s43)\n{x43[2]:.2f}% / {y43[2]:.2f}%",
                 (x43[2], y43[2]), xytext=(-18, 12), textcoords="offset points",
                 fontsize=6.9, color="#1B4F72", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#EAF2F8", edgecolor="#1B4F72", lw=0.65),
                 arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.85))
    ax2.annotate("DAC (s44)", (x44[0], y44[0]), xytext=(-34, -14), textcoords="offset points",
                 fontsize=7.0, color="#C0392B", fontweight="bold")
    ax2.annotate("S4G (s44)", (x44[4], y44[4]), xytext=(-12, 9), textcoords="offset points",
                 fontsize=7.0, color="#C0392B", fontweight="bold")
    ax2.annotate(f"Fusion α=0.50 (s44)\n{x44[2]:.2f}% / {y44[2]:.2f}%",
                 (x44[2], y44[2]), xytext=(-28, 13), textcoords="offset points",
                 fontsize=6.9, color="#922B21", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.65),
                 arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.85))

    ax2.set_xlabel("Tier 1: Native FLY2 e40 mAP (%, 850 Gallery)")
    ax2.set_ylabel("Tier 4: External IR-VL328 e40 mAP (%)")
    ax2.set_xlim(60.5, 83.2)
    ax2.set_ylim(5.7, 13.5)
    ax2.set_title("(b) Training-Free Compromise: Weight Interp. vs. Score Fusion", fontweight="bold", loc="left")
    style_axes(ax2)
    ax2.legend(loc="lower left", frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
               fontsize=6.9, ncol=2, columnspacing=0.75, handletextpad=0.35)

    fig.tight_layout()
    out_dir = args.output_dir if args.output_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "factorial_and_pareto_fusion.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "ModDate": None})
    if args.output_dir is None:
        out_png = here.parent / "analysis/factorial_and_pareto_fusion_preview.png"
        if out_png.parent.exists():
            fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Generated Fig. 6 (2x2 factorial with LOO + Pareto): {out_pdf}")


if __name__ == "__main__":
    main()
