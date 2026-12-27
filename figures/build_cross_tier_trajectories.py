"""Reproducible generator for Fig. 3 (upgraded 2x2): Seed-43 cross-tier trajectories + 850-gallery distractor crossover."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


def load_data(root: Path):
    if (root / "results/metrics/fly2_seed43_trajectories.json").exists():
        f2 = json.loads((root / "results/metrics/fly2_seed43_trajectories.json").read_text(encoding="utf-8"))
        f3 = json.loads((root / "results/metrics/fly3_stageA_summary.json").read_text(encoding="utf-8"))
        ir = json.loads((root / "results/metrics/irvl328_stageA_summary.json").read_text(encoding="utf-8"))
        ir40 = json.loads((root / "results/metrics/irvl328_seed43_analysis.json").read_text(encoding="utf-8"))
        aud = json.loads((root / "results/audits/tgrs_revision_audits_20261224.json").read_text(encoding="utf-8"))
    else:
        p = root / "paper_cross_sortie_20261220"
        d = root / "DSA消融评测"
        f2 = json.loads((p / "analysis/fly2_trajectories.json").read_text(encoding="utf-8"))
        f3 = json.loads((d / "FLY3未曝光航次_20261222/stageA_trajectories/fly3_stageA_summary.json").read_text(encoding="utf-8"))
        ir = json.loads((d / "外部验证_20261221/results_20261222/stageA_trajectories/irvl328_stageA_summary.json").read_text(encoding="utf-8"))
        ir40 = json.loads((d / "外部验证_20261221/results_20261222/irvl328_analysis.json").read_text(encoding="utf-8"))
        aud = json.loads((p / "analysis/tgrs_revision_audits_20261224.json").read_text(encoding="utf-8"))
    return f2, f3, ir, ir40, aud


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.spines["left"].set_color("#34495E")
    ax.spines["bottom"].set_color("#34495E")
    ax.grid(True, ls="--", lw=0.55, color="#D5DBDB", alpha=0.8)
    ax.tick_params(colors="#2C3E50", labelsize=7.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    root = here.parent.parent if (here.parent / "manuscript.tex").exists() else here.parent
    f2, f3, ir, ir40, aud = load_data(root)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.0,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.2), dpi=240)
    epochs_all = [5, 10, 15, 20, 25, 30, 35, 40]

    # Cohesive editorial Nature/TGRS palette
    styles = {
        "strong_dac":          {"label": "Strong DAC",  "color": "#5C6B73", "marker": "s", "ls": "--", "ms": 5.2},
        "ordinary":            {"label": "Paired FDA",  "color": "#1B4F72", "marker": "o", "ls": "-",  "ms": 5.6},
        "exposure":            {"label": "Exposure",    "color": "#C0392B", "marker": "^", "ls": "-",  "ms": 5.8},
        "mask":                {"label": "DSA-Mask",    "color": "#7D3C98", "marker": "D", "ls": "-",  "ms": 5.0},
        "random":              {"label": "Random-Mask", "color": "#16A085", "marker": "P", "ls": "-",  "ms": 5.6},
        "subset22_exposure":   {"label": "Subset-Exp",  "color": "#D68910", "marker": "v", "ls": "-",  "ms": 5.6},
        "subset22_alt_native": {"label": "Alt-Native",  "color": "#A0620E", "marker": "x", "ls": ":",  "ms": 5.6},
    }

    # --- Panel (a): Tier 1 Native FLY2 (fixed y-axis lower bound so e5=56.80 is NOT clipped!) ---
    ax = axes[0, 0]
    f2_map = {
        "strong_dac": "s43_dac",
        "ordinary": "s43_fda",
        "exposure": "s43_exp",
        "mask": "s43_mask",
        "random": "s43_rand",
        "subset22_exposure": "s43_subexp",
        "subset22_alt_native": "s43_altnat",
    }
    for key, f2k in f2_map.items():
        if f2k not in f2:
            continue
        pts = f2[f2k]
        xs = [p["epoch"] for p in pts]
        ys = [p["mAP"] for p in pts]
        st = styles[key]
        kw = dict(markeredgecolor="white", markeredgewidth=0.75) if st["marker"] != "x" else {}
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"],
                ls=st["ls"], markersize=st["ms"], lw=1.65, **kw)
        b_i = max(range(len(ys)), key=lambda i: ys[i])
        ax.plot(xs[b_i], ys[b_i], marker="*", color=st["color"], markersize=10.5,
                markeredgecolor="white", markeredgewidth=0.65, zorder=6)

    ax.annotate(
        "FDA peak 80.55% (e25)\n−5.21 pp drop by e40",
        xy=(25, 80.55), xytext=(9.0, 82.8),
        fontsize=7.3, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EAF2F8", edgecolor="#1B4F72", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_title("(a) Tier 1: Native FLY2 Trajectories (850 Gallery)", fontweight="bold", loc="left")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("mAP (%)")
    ax.set_xticks(epochs_all)
    ax.set_ylim(54.5, 87.5)  # cleanly includes Exposure e5 = 56.80%!
    style_axes(ax)

    # --- Panel (b): Tier 3 Unexposed FLY3 ---
    ax = axes[0, 1]
    arms_f3 = f3["arms"]
    prefix_f3 = {
        "strong_dac": "s43_strong_dac",
        "ordinary": "s43_ordinary",
        "exposure": "s43_exposure",
        "mask": "s43_mask",
        "random": "s43_random",
        "subset22_exposure": "s43_subset22_exposure",
        "subset22_alt_native": "s43_subset22_alt_native",
    }
    ax.axhspan(14.78, 16.33, xmin=0.41, xmax=0.98, color="#C0392B", alpha=0.075, zorder=0)
    ax.axhspan(12.41, 13.12, xmin=0.41, xmax=0.98, color="#1B4F72", alpha=0.075, zorder=0)
    for key, pref in prefix_f3.items():
        xs, ys = [], []
        for ep in epochs_all:
            ak = f"{pref}_e{ep}"
            if ak in arms_f3:
                xs.append(ep)
                ys.append(arms_f3[ak]["metric_percent"]["mAP"])
        st = styles[key]
        kw = dict(markeredgecolor="white", markeredgewidth=0.75) if st["marker"] != "x" else {}
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"],
                ls=st["ls"], markersize=st["ms"], lw=1.65, **kw)

    ax.text(39.6, 16.45, "44-anchor exposed band (14.78–16.33%, e20–e40)",
            ha="right", va="bottom", fontsize=7.0, color="#922B21", fontweight="bold")
    ax.text(39.6, 12.18, "Non-exposed band (12.41–13.12%)",
            ha="right", va="top", fontsize=7.0, color="#1B4F72", fontweight="bold")
    ax.set_title("(b) Tier 3: Unexposed FLY3 Trajectories (493 TIR)", fontweight="bold", loc="left")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("mAP (%)")
    ax.set_xticks(epochs_all)
    ax.set_ylim(11.3, 17.0)
    style_axes(ax)

    # --- Panel (c): Tier 4 External IR-VL328 (Selected Checkpoints) ---
    ax = axes[1, 0]
    arms_ir = ir["arms"]
    m_ir = ir40["metrics"]
    e40_ir = {
        "strong_dac": m_ir["dac_e40"]["mAP"],
        "ordinary": m_ir["ordinary_e40"]["mAP"],
        "exposure": m_ir["exposure_e40"]["mAP"],
        "mask": m_ir["mask_e40"]["mAP"],
        "random": m_ir["random_e40"]["mAP"],
        "subset22_exposure": 9.9041,
        "subset22_alt_native": 9.1981,
    }
    # Merge StageA + FLY2-best + e40 audited IR-VL328 points
    extra_ir = {
        "strong_dac": {35: m_ir["dac_best"]["mAP"]},
        "ordinary": {25: m_ir["ordinary_best"]["mAP"]},
        "exposure": {30: m_ir["exposure_best"]["mAP"]},
        "mask": {35: m_ir["mask_best"]["mAP"]},
        "random": {35: m_ir["random_best"]["mAP"]},
        "subset22_exposure": {25: 10.0029},
        "subset22_alt_native": {25: 9.7662},
    }
    for key, pref in prefix_f3.items():
        pts = {}
        for ep in [15, 25, 30, 35, 40]:
            ak = f"{pref}_e{ep}"
            if ak in arms_ir:
                pts[ep] = arms_ir[ak]["metric_percent"]["mAP"]
        if key in extra_ir:
            pts.update(extra_ir[key])
        if key in e40_ir:
            pts[40] = e40_ir[key]
        xs = sorted(pts.keys())
        ys = [pts[e] for e in xs]
        st = styles[key]
        kw = dict(markeredgecolor="white", markeredgewidth=0.75) if st["marker"] != "x" else {}
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"],
                ls=st["ls"], markersize=st["ms"], lw=1.65, **kw)

    ax.annotate("Subset-Exp peak 10.00% (e25)", xy=(25, 10.00), xytext=(28.5, 10.22),
                fontsize=7.0, fontweight="bold", color="#9A6108",
                arrowprops=dict(arrowstyle="->", color="#D68910", lw=0.9))
    ax.annotate("FDA peak 9.17% (e25)", xy=(25, 9.17), xytext=(15.4, 9.65),
                fontsize=7.0, fontweight="bold", color="#1B4F72",
                arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9))
    ax.set_title("(c) Tier 4: External IR-VL328 (Selected Checkpoints)", fontweight="bold", loc="left")
    ax.set_xlabel("Evaluated Checkpoint Epoch")
    ax.set_ylabel("mAP (%)")
    ax.set_xticks([15, 25, 30, 35, 40])
    ax.set_ylim(7.0, 10.65)
    style_axes(ax)

    # --- Panel (d): NEW P1-4 Counterfactual FLY2 Gallery Distractor Subsampling Crossover ---
    ax = axes[1, 1]
    mech = aud["fly2_distractor_mechanism_s43_selected"]
    gsizes = mech["gallery_sizes"]
    arm_style_map = [
        ("Strong DAC", "strong_dac"),
        ("Paired FDA", "ordinary"),
        ("Exposure", "exposure"),
        ("DSA-Mask", "mask"),
        ("Random-Mask", "random"),
    ]
    for arm_name, skey in arm_style_map:
        curve = mech["arms"][arm_name]["subsample_curve"]
        ys = [curve[str(g)]["mean_mAP"] for g in gsizes]
        stds = [curve[str(g)]["std_mAP"] for g in gsizes]
        st = styles[skey]
        ax.plot(gsizes, ys, color=st["color"], marker=st["marker"], ls=st["ls"],
                markersize=st["ms"], lw=1.75, markeredgecolor="white", markeredgewidth=0.75)
        ax.fill_between(gsizes, [y - s for y, s in zip(ys, stds)],
                        [y + s for y, s in zip(ys, stds)], color=st["color"], alpha=0.10)

    ax.axvline(69, color="#7F8C8D", ls=":", lw=0.9)
    ax.annotate(
        "Val-only (69 IR):\nExposure (+1.54 pp) > FDA",
        xy=(69, 98.95), xytext=(175, 97.6),
        fontsize=7.0, fontweight="bold", color="#922B21",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.9),
    )
    ax.annotate(
        "Full 850 (781 train dist.):\n100% of Top-1 errors are\ntrain distractors; FDA leads",
        xy=(850, 80.55), xytext=(420, 74.2),
        fontsize=7.0, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EAF2F8", edgecolor="#1B4F72", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax.set_title("(d) Counterfactual FLY2 Gallery Size Crossover (200 Draws)", fontweight="bold", loc="left")
    ax.set_xlabel("Gallery Size G (69 Held-Out Positives + Train Distractors)")
    ax.set_ylabel("mAP (%)")
    ax.set_xticks(gsizes)
    ax.set_ylim(72.0, 101.2)
    style_axes(ax)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=7, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
               fontsize=7.8, columnspacing=1.1, handletextpad=0.45)
    fig.tight_layout(rect=[0, 0, 1, 0.935])

    out_dir = args.output_dir if args.output_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "cross_tier_trajectories.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "ModDate": None})
    if args.output_dir is None:
        out_png = here.parent / "analysis/cross_tier_trajectories_preview.png"
        if out_png.parent.exists():
            fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Generated Fig. 3 (2x2 trajectories + distractor crossover): {out_pdf}")


if __name__ == "__main__":
    main()
