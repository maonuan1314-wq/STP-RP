"""Fig. 7: Compiled Flash estimates on STM32 (standard linear horizontal bar chart + zoomed insets).
Data sources: data/STM32_RESULTS.csv + data/STM32_deployment.csv.
Main-axes row guides & tint behind zoomed insets terminate cleanly at the zoom-box edge so zero
background strokes pass underneath inset text.
Double-column figure width: 514.07 pt (181.35 mm).
"""

from __future__ import annotations

import csv
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797897600")
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR.parent / "build"
DATA_93 = OUTPUT_DIR.parent / "data" / "STM32_RESULTS.csv"
DATA_28 = OUTPUT_DIR.parent / "data" / "STM32_deployment.csv"
DEST = OUTPUT_DIR / "Fig06_STM32_Flash"
QA_DIR = OUTPUT_DIR / "qa"

I = "Identity"
METHODS = (
    I,
    "Gaussian RP",
    "SRP",
    "SRHT",
    "Gaussian TRP",
    "STP-Gaussian",
    "Dense-T",
    "STP-Trainable",
)
HERO_METHODS = {"STP-Gaussian", "STP-Trainable"}
PANELS = (
    ("Projection", "(a) Projection only"),
    ("SVM", "(b) Linear SVM"),
    ("MLP", "(c) MLP (H7S78-DK)"),
)

W_PT, H_PT = 514.07, 182.0
LEFT_PT, GUTTER_PT, RIGHT_PT = 58.0, 16.0, 11.0
COL_W = (W_PT - LEFT_PT - 2.0 * GUTTER_PT - RIGHT_PT) / 3.0  # 137.69 pt
Y0, AX_H = 35.5, 138.0
X_LIM = (0.0, 2000.0)

INK = "#22272D"
MUTED = "#7E8790"
HERO_INK = "#114D46"
HERO_BAND = "#EDF6F4"
GRID = "#E7ECEF"
GROUP_RULE = "#C2CCD6"
ZOOM_EDGE = "#5E6B78"
CONN_COLOR = "#8E9AA6"

HERO_BAR = ("#166B61", "#0F4C45")
BASE_BAR = ("#C4D7EA", "#3B638C")
REF_BAR = ("#D2D8DE", "#6D7782")

SHORT_LABEL = {
    I: "Identity",
    "SRP": "SRP",
    "SRHT": "SRHT",
    "Gaussian TRP": "TRP",
    "STP-Gaussian": "STP",
}

STYLE = {
    "font.family": "Times New Roman",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.58,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "stp-fig06-v6-clean",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
    "axes.axisbelow": True,
}


def load_data() -> dict[tuple[str, str], Decimal]:
    obs: dict[tuple[str, str, str], int] = {}
    with DATA_93.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["head"], r["method"], r["board"])
            obs[key] = int(r["compiled_flash_B"])
    with DATA_28.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["head"], r["method"], r["board"])
            val = int(r["compiled_flash_B"])
            if key in obs:
                assert obs[key] == val
            else:
                obs[key] = val

    out: dict[tuple[str, str], Decimal] = {}
    for head, _ in PANELS:
        for m in METHODS:
            if head == "Projection" and m == I:
                continue
            if head == "MLP":
                bval = obs[head, m, "STM32H7S78-DK"]
                assert bval > 0
                out[head, m] = Decimal(bval) / Decimal(1024)
            else:
                a = obs[head, m, "STM32H7S78-DK"]
                b = obs[head, m, "NUCLEO-H743ZI2"]
                assert a == b and a > 0
                out[head, m] = Decimal(a) / Decimal(1024)
    return out


def fmt_1d(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):,.1f}"


def bar_style(method: str) -> tuple[str, str]:
    if method in HERO_METHODS:
        return HERO_BAR
    if method == I:
        return REF_BAR
    return BASE_BAR


def draw(values: dict[tuple[str, str], Decimal]) -> None:
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")
    axes_list = []
    inset_axes = []
    labs = []
    bars_all = []
    objs = []

    for j, (head, title) in enumerate(PANELS):
        x0 = LEFT_PT + j * (COL_W + GUTTER_PT)
        ax = fig.add_axes([x0 / W_PT, Y0 / H_PT, COL_W / W_PT, AX_H / H_PT])
        ax.set_gid(chr(97 + j))
        axes_list.append(ax)

        ax.set_xlim(*X_LIM)
        ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
        ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.set_yticks(range(len(METHODS)))

        if j == 0:
            ax.set_yticklabels(METHODS)
            for tick_lbl, m in zip(ax.get_yticklabels(), METHODS):
                if m in HERO_METHODS:
                    tick_lbl.set_fontweight("bold")
                    tick_lbl.set_color(HERO_INK)
            objs.extend(ax.get_yticklabels())
        else:
            ax.set_yticklabels([])

        ax.tick_params(axis="y", length=0, pad=3.8, labelsize=7.3)
        ax.tick_params(axis="x", length=2.4, width=0.55, pad=2.1, labelsize=7.2)
        ax.set_xlabel("Estimated Flash (KiB)", fontsize=7.8, labelpad=2.0)
        objs.extend(ax.get_xticklabels())

        has_inset = head in ("Projection", "SVM")
        zx_max = 205.0 if head == "Projection" else 225.0

        # Draw row highlight bands & dividers; terminate rows 2..5 guides at zoom-box edge in panels (a)-(b)
        # so zero background strokes/fills cross underneath inset labels.
        for n, m in enumerate(METHODS):
            if m in HERO_METHODS:
                if has_inset and n == 5:
                    ax.add_patch(
                        Rectangle(
                            (0.0, n - 0.5),
                            zx_max,
                            1.0,
                            facecolor=HERO_BAND,
                            edgecolor="none",
                            zorder=0.05,
                        )
                    )
                else:
                    ax.axhspan(n - 0.5, n + 0.5, facecolor=HERO_BAND, edgecolor="none", zorder=0.05)
            if n < len(METHODS) - 1:
                is_sep = n in (0, 5)
                x_end = zx_max if (has_inset and n in (2, 3, 4)) else X_LIM[1]
                ax.plot(
                    [0.0, x_end],
                    [n + 0.5, n + 0.5],
                    color=GROUP_RULE if is_sep else GRID,
                    linewidth=0.55 if is_sep else 0.40,
                    linestyle=(0, (2.6, 1.8)) if is_sep else "-",
                    zorder=0.15,
                )

        zoomed_rows = {2, 3, 4, 5} if has_inset else set()

        for n, m in enumerate(METHODS):
            if head == "Projection" and m == I:
                dash = ax.annotate(
                    "—",
                    (0.0, n),
                    xytext=(4.0, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7.2,
                    color=MUTED,
                    zorder=4.0,
                )
                labs.append((dash, ax))
                continue

            is_hero = m in HERO_METHODS
            val = values[head, m]
            fc, ec = bar_style(m)
            bar = ax.barh(
                n,
                float(val),
                height=0.58,
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.45,
                zorder=2.0,
            )[0]
            bar.set_gid(f"{head}-{m.replace(' ', '_')}")
            bars_all.append(bar)

            if n not in zoomed_rows:
                lab = ax.annotate(
                    fmt_1d(val),
                    (float(val), n),
                    xytext=(2.6, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    color=HERO_INK if is_hero else INK,
                    fontweight="bold" if is_hero else "normal",
                    fontsize=6.75,
                    zorder=4.5,
                )
                labs.append((lab, ax))

        if has_inset:
            zrect = Rectangle(
                (0.0, 1.56),
                zx_max,
                3.88,
                facecolor="none",
                edgecolor=ZOOM_EDGE,
                linewidth=0.55,
                linestyle=(0, (2.2, 1.4)),
                zorder=6.0,
            )
            ax.add_patch(zrect)

            # Strictly match the 4 methods enclosed by the dashed zoom box (rows 2..5) in BOTH (a) and (b)
            inset_methods = ("SRP", "SRHT", "Gaussian TRP", "STP-Gaussian")
            ibounds = [0.43, 0.33, 0.54, 0.39]
            ax_in = ax.inset_axes(ibounds, zorder=12)
            inset_axes.append(ax_in)
            ax_in.set_facecolor("white")

            in_xlim = 240.0 if head == "Projection" else 300.0
            ax_in.set_xlim(0.0, in_xlim)
            if head == "Projection":
                ax_in.set_xticks([0, 100, 200], ["0", "100", "200"])
            else:
                ax_in.set_xticks([0, 100, 200, 300], ["0", "100", "200", "300"])
            ax_in.set_ylim(len(inset_methods) - 0.5, -0.5)
            ax_in.set_yticks(range(len(inset_methods)))
            ax_in.set_yticklabels([SHORT_LABEL[m] for m in inset_methods])
            ax_in.tick_params(axis="x", labelsize=6.4, length=1.8, width=0.45, pad=1.5, colors=INK)
            ax_in.tick_params(axis="y", labelsize=6.4, length=0, pad=2.0, colors=INK)

            for tlbl, m in zip(ax_in.get_yticklabels(), inset_methods):
                if m in HERO_METHODS:
                    tlbl.set_fontweight("bold")
                    tlbl.set_color(HERO_INK)

            for sp in ax_in.spines.values():
                sp.set_visible(True)
                sp.set_color(ZOOM_EDGE)
                sp.set_linewidth(0.55)

            for k, m in enumerate(inset_methods):
                is_hero = m in HERO_METHODS
                if is_hero:
                    ax_in.axhspan(
                        k - 0.5, k + 0.5, facecolor=HERO_BAND, edgecolor="none", zorder=0.05
                    )
                val = values[head, m]
                fc, ec = bar_style(m)
                in_bar = ax_in.barh(
                    k,
                    float(val),
                    height=0.58,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.42,
                    zorder=2.0,
                )[0]
                bars_all.append(in_bar)
                in_lab = ax_in.annotate(
                    fmt_1d(val),
                    (float(val), k),
                    xytext=(2.2, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold" if is_hero else "normal",
                    color=HERO_INK if is_hero else INK,
                    zorder=4.5,
                )
                labs.append((in_lab, ax_in))

            for y_main, y_in in [(1.56, -0.5), (5.44, len(inset_methods) - 0.5)]:
                cp = ConnectionPatch(
                    xyA=(zx_max, y_main),
                    coordsA=ax.transData,
                    xyB=(0.0, y_in),
                    coordsB=ax_in.transData,
                    color=CONN_COLOR,
                    linewidth=0.48,
                    zorder=1.5,
                )
                fig.add_artist(cp)

        objs.append(
            fig.text(
                (x0 + COL_W / 2.0) / W_PT,
                6.5 / H_PT,
                title,
                ha="center",
                va="center",
                fontsize=8.2,
            )
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for label, ax_owner in labs:
        box = label.get_window_extent(renderer)
        assert ax_owner.bbox.contains(box.x0, box.y0) and ax_owner.bbox.contains(box.x1, box.y1), (
            label.get_text()
        )
        assert not any(box.overlaps(b) for b in boxes), label.get_text()
        boxes.append(box)
    for obj in objs:
        rect = obj.get_window_extent(renderer)
        assert fig.bbox.contains(rect.x0, rect.y0) and fig.bbox.contains(rect.x1, rect.y1), str(obj)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            axes=axes_list,
            exclude_axes=inset_axes,
            panel_ids=["a", "b", "c"],
            row_groups=[["a", "b", "c"]],
            json_out=QA_DIR / "Fig06_STM32_Flash.alignment.json",
            overlay_svg=QA_DIR / "Fig06_STM32_Flash.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )

    fig.savefig(DEST.with_suffix(".pdf"))
    fig.savefig(QA_DIR / (DEST.name + ".svg"))
    fig.savefig(QA_DIR / (DEST.name + ".png"), dpi=600)
    plt.close(fig)
    print("Exported", DEST)


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        draw(load_data())
