"""Build Fig. 4: Matched 22-anchor / 432-event same-sortie vs. cross-sortie disentanglement (top-journal forest plot)."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    root = here.parent.parent if (here.parent / "manuscript.tex").exists() else here.parent
    if (root / "results/metrics/subset22_full_4tier_analysis.json").exists():
        data = json.loads((root / "results/metrics/subset22_full_4tier_analysis.json").read_text(encoding="utf-8"))
    else:
        data = json.loads((root / "results/metrics/subset22_full_4tier_analysis.json").read_text(encoding="utf-8"))

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.7,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.25), dpi=240,
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.18, top=0.84, wspace=0.22)

    c_exp = data["contrasts"]["subset22_exposure_minus_ordinary"]
    c_alt = data["contrasts"]["subset22_alt_native_minus_ordinary"]
    c_diff = data["contrasts"]["subset22_exposure_minus_subset22_alt_native"]

    labels = [
        "Tier 1: FLY2 native\n(selected)",
        "Tier 1: FLY2 native\n(fixed e40)",
        "Tier 2: FLY1 exposed\n(all 54, e40)",
        "Tier 3: FLY3 unexposed\n(all 130, e40)",
        "Tier 4: IR-VL328 ext.\n(all 128, e40)",
    ]
    keys = ["FLY2_best", "FLY2_e40", "FLY1_all", "FLY3_all", "IRVL328_e40"]
    y_base = np.arange(len(labels))[::-1]
    off = 0.16

    col_exp = "#16A085"
    col_alt = "#A0620E"
    col_diff = "#1B4F72"

    # Subtle alternating horizontal row bands for effortless visual scanning
    for idx, y in enumerate(y_base):
        if idx % 2 == 0:
            ax1.axhspan(y - 0.46, y + 0.46, color="#F4F6F7", zorder=0)
            ax2.axhspan(y - 0.46, y + 0.46, color="#F4F6F7", zorder=0)

    ax1.axvline(0.0, color="#7F8C8D", lw=0.95, ls="--", zorder=1)
    ax2.axvline(0.0, color="#7F8C8D", lw=0.95, ls="--", zorder=1)

    def get_entry(cdict, k):
        if k == "FLY2_best":
            return cdict["FLY2"]["best"]
        if k == "FLY2_e40":
            return cdict["FLY2"]["e40"]
        if k == "FLY1_all":
            return cdict["FLY1"]["all"]
        if k == "FLY3_all":
            return cdict["FLY3_e40"]["all"]
        return cdict["IRVL328_e40"]

    for idx, k in enumerate(keys):
        y = y_base[idx]
        d_e = get_entry(c_exp, k)
        d_a = get_entry(c_alt, k)
        de, (lo_e, hi_e) = d_e["delta_mAP_pp"], d_e["loo_minmax_pp"]
        da, (lo_a, hi_a) = d_a["delta_mAP_pp"], d_a["loo_minmax_pp"]
        ax1.errorbar(
            de, y + off,
            xerr=[[de - lo_e], [hi_e - de]],
            fmt="^", color=col_exp, ecolor=col_exp, elinewidth=1.6, capsize=2.8,
            markersize=6.2, markeredgecolor="white", markeredgewidth=0.7,
            label="Subset-Exp (22 FLY1, 432 ev.)" if idx == 0 else None, zorder=4,
        )
        ax1.errorbar(
            da, y - off,
            xerr=[[da - lo_a], [hi_a - da]],
            fmt="s", color=col_alt, ecolor=col_alt, elinewidth=1.6, capsize=2.8,
            markersize=5.4, markeredgecolor="white", markeredgewidth=0.7,
            label="Alt-Native (55 FLY2, 432 ev.)" if idx == 0 else None, zorder=4,
        )

    ax1.set_title("(a) Effect vs. Paired FDA (432 Matched Events)", loc="left", fontweight="bold", pad=8)
    ax1.set_yticks(y_base, labels=labels)
    ax1.set_ylim(-0.55, len(labels) - 0.45)
    ax1.set_xlim(-6.6, 4.9)
    ax1.set_xticks([-6, -3, 0, 3])
    ax1.set_xlabel("Paired ΔmAP vs. Paired FDA with LOO Span (pp)")
    ax1.grid(axis="x", ls=":", lw=0.55, color="#D5DBDB")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D5DBDB",
               borderpad=0.35, handletextpad=0.4)

    for idx, k in enumerate(keys):
        y = y_base[idx]
        d = get_entry(c_diff, k)
        dd, (lo_d, hi_d) = d["delta_mAP_pp"], d["loo_minmax_pp"]
        c = "#1E8449" if lo_d > 0 else "#5D6D7E"
        ax2.errorbar(
            dd, y,
            xerr=[[dd - lo_d], [hi_d - dd]],
            fmt="o", color=c, ecolor=c, elinewidth=1.8, capsize=3.0,
            markersize=6.0, markeredgecolor="white", markeredgewidth=0.75, zorder=4,
        )
        ha = "left" if dd >= 0 else "right"
        x_txt = hi_d + 0.22 if dd >= 0 else lo_d - 0.22
        if idx == 2:
            ax2.text(dd, y + 0.24, f"{dd:+.2f} pp", ha="center", va="bottom",
                     fontsize=7.4, fontweight="bold", color=c)
        else:
            ax2.text(x_txt, y, f"{dd:+.2f}", ha=ha, va="center",
                     fontsize=7.3, fontweight="bold", color=c)

    ax2.set_title("(b) Matched-Event Contrast: FLY1 − Alt-Native", loc="left", fontweight="bold", pad=8)
    ax2.set_yticks(y_base, labels=[""] * len(labels))
    ax2.set_ylim(-0.55, len(labels) - 0.45)
    ax2.set_xlim(-2.4, 6.1)
    ax2.set_xticks([-2, 0, 2, 4, 6])
    ax2.set_xlabel("Cross-Sortie minus Same-Sortie ΔmAP (pp)")
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.grid(axis="x", ls=":", lw=0.55, color="#D5DBDB")

    out_dir = args.output_dir if args.output_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = out_dir / "same_sortie_disentanglement.pdf"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "ModDate": None})
    if args.output_dir is None:
        png_out = here.parent / "analysis/same_sortie_disentanglement_preview.png"
        if png_out.parent.exists():
            fig.savefig(png_out, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Generated Fig. 4: {pdf_out}")


if __name__ == "__main__":
    main()
