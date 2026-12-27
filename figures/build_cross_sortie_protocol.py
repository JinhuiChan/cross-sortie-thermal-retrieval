"""Render Fig. 1: Top-journal four-tier study design, matched controls, and 2x2 auxiliary-supervision matrix."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw(output: Path, preview: Path | None = None):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.6, 3.65), dpi=240)
    ax.set(xlim=(0, 100), ylim=(0, 106))
    ax.axis("off")

    ink = "#14212B"
    muted = "#425466"
    header_bg = "#1B365D"

    def col_header(x, w, title):
        ax.add_patch(FancyBboxPatch(
            (x, 97.5), w, 6.2, boxstyle="round,pad=0.25,rounding_size=1.0",
            linewidth=0, facecolor=header_bg,
        ))
        ax.text(x + w / 2, 100.6, title, fontsize=8.0, color="white",
                fontweight="bold", ha="center", va="center")

    def card(x, y, w, h, title, lines, face, border, accent):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.28,rounding_size=1.1",
            linewidth=0.85, edgecolor=border, facecolor=face,
        ))
        # Left vertical accent bar
        ax.add_patch(FancyBboxPatch(
            (x + 0.15, y + 0.8), 0.75, h - 1.6,
            boxstyle="round,pad=0.0,rounding_size=0.35",
            linewidth=0, facecolor=accent,
        ))
        ax.text(x + 2.0, y + h - 3.6, title, fontsize=7.6, color=ink,
                fontweight="bold", va="center", ha="left")
        step = (h - 7.0) / max(len(lines), 1)
        for idx, line in enumerate(lines):
            ax.text(x + 2.0, y + h - 7.8 - idx * min(step, 4.3), line,
                    fontsize=6.7, color=muted, va="center", ha="left")

    col_header(0.8, 29.5, "(a) Matched Training Inputs")
    col_header(34.8, 30.2, "(b) 23 Runs / 13 Configurations")
    col_header(69.5, 29.7, "(c) Four-Tier Complete Galleries")

    # Column (a)
    card(0.8, 66.0, 29.5, 28.0, "FLY2 native corpus (Gansu)",
         ["781 TIR views, 306 locations",
          "Native IR fixed as 7×7 FDA donor",
          "ConvNeXt-B · 40 ep · 1,520 upd."],
         "#F4F8FB", "#9BB8CE", "#1B4F72")
    card(0.8, 37.0, 29.5, 25.0, "FLY1 target exposure (44)",
         ["44 fixed FLY1 TIR views (0 pos. ov.)",
          "901 / 884 / 880 events (s42/43/44)",
          "Shared location IDs preserved"],
         "#F2FAF7", "#8DC3B3", "#16A085")
    card(0.8, 10.5, 29.5, 22.5, "22-anchor multi-view subset",
         ["22 anchors with ≥2 native TIR views",
          "22 FLY1 vs. 55 alt-native TIR files",
          "432 (s43) / 424 (s44) matched ev."],
         "#FEF9F0", "#DFBA74", "#D68910")

    # Column (b) — now explicitly includes 2x2 Auxiliary Supervision!
    card(34.8, 74.0, 30.2, 20.0, "DAC native, FDA & exposure",
         ["Strong DAC (no FDA), Paired FDA",
          "44-anchor Exposure (s42–s44)"],
         "#F4F8FB", "#9BB8CE", "#1B4F72")
    card(34.8, 53.0, 30.2, 18.0, "DSA masking & 22-anchor controls",
         ["DSA-Mask (s42–44) & Random-Mask",
          "Subset-Exp (FLY1) vs. Alt-Native"],
         "#F8F4FA", "#BA9BC9", "#7D3C98")
    card(34.8, 32.0, 30.2, 18.0, "Sample4Geo pure InfoNCE suite",
         ["Pure InfoNCE (s43/44), +FDA, +Exp",
          "Sample4Geo-HN (confounded audit)"],
         "#F2FAF4", "#8EC49E", "#1E8449")
    card(34.8, 10.5, 30.2, 18.5, "2×2 Auxiliary-supervision matrix",
         ["CSC-Only (0.1, 0) & DSA-Only (0, 0.6)",
          "+ Training-free interp. & score fusion"],
         "#FDF3F2", "#DDA09A", "#C0392B")

    # Column (c)
    card(69.5, 74.0, 29.7, 20.0, "Tier 1: FLY2 native (Gansu)",
         ["33 q / 850 IR (69 pos, 781 tr. dist.)",
          "0 pos. ov. · 850 vs. 69 gallery audit"],
         "#F4F8FB", "#9BB8CE", "#1B4F72")
    card(69.5, 53.0, 29.7, 18.0, "Tier 2: FLY1 exposed (Gansu)",
         ["54 q (43 abs.) / 1,974 IR · fixed e40",
          "44 exposed IR strictly distractors"],
         "#F2FAF7", "#8DC3B3", "#16A085")
    card(69.5, 32.0, 29.7, 18.0, "Tier 3: FLY3 unexposed (Gansu)",
         ["130 q (115 abs, 112 strict) / 493 IR",
          "0 train/exp. IR overlap · e40 & best"],
         "#FEF9F0", "#DFBA74", "#D68910")
    card(69.5, 10.5, 29.7, 18.5, "Tier 4: IR-VL328 (Jiangsu)",
         ["128 q / 18,480 IR (7,040 positives)",
          "0 byte ov. (24,217 FastSearch imgs)"],
         "#FDF3F2", "#DDA09A", "#C0392B")

    # Connectors between columns
    for y_arr in [83.5, 50.0, 20.5]:
        ax.add_patch(FancyArrowPatch(
            (30.7, y_arr), (34.4, y_arr),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=1.05, color="#5D6D7E",
        ))
        ax.add_patch(FancyArrowPatch(
            (65.4, y_arr), (69.1, y_arr),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=1.05, color="#5D6D7E",
        ))

    # Bottom footer banner
    ax.add_patch(FancyBboxPatch(
        (0.8, 1.2), 98.4, 6.2, boxstyle="round,pad=0.2,rounding_size=0.9",
        linewidth=0.6, edgecolor="#D0D7DE", facecolor="#F6F8FA",
    ))
    ax.text(
        50.0, 4.3,
        "23 audited runs (13 configs; 21 externally scored: 19 core + 2 factorial) · Identical ConvNeXt-B init, 65,536 loss scaling, per-seed ledgers (s42–s44)",
        ha="center", va="center", fontsize=6.8, color="#2C3E50", fontweight="medium",
    )

    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03,
                metadata={"CreationDate": None, "ModDate": None})
    if preview and preview.parent.exists():
        fig.savefig(preview, dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Generated Fig. 1: {output}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    out_dir = args.output_dir if args.output_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)
    preview = (here.parent / "analysis/cross_sortie_protocol_preview.png") if args.output_dir is None else None
    draw(out_dir / "cross_sortie_protocol.pdf", preview)
