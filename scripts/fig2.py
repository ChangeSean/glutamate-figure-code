"""Build Figure 2 from the H4 recording and the three frozen Product fits."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from symbol_greek import finish_svg, greek, inline_greek, release_symbol, use_symbol

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

FIT_FRAMES = (27, 38)
UNUSED_FRAMES = (29, 36)
EXCLUDED_FRAMES = (31, 32, 33, 34)
DISPLAY_FRAMES = (27, 29, 31, 33, 36, 38)
CROP_X, CROP_Y, CROP_SIDE = 51, 68, 81
WOUND_X, WOUND_Y = 90, 109
CROP = np.s_[CROP_Y : CROP_Y + CROP_SIDE, CROP_X : CROP_X + CROP_SIDE]
ANNULI_UM = ((0, 100), (100, 200), (200, 300))


def render(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    with np.load(DATA / "fig12_h4.npz") as images:
        raw = {f: images[f"crop_{f}"] for f in DISPLAY_FRAMES if f != 27}
        raw[27] = images["frame_27"][CROP]
        pixel_um = float(images["um_per_pixel"])
        raw_limits = images["raw_limits"]
    with np.load(DATA / "fig2_product.npz") as data:
        maps = dict(zip(data["display_frames"], data["prediction_crops"]))
        measured = dict(zip(data["reference_frames"], data["references"]))
        time_by_frame = dict(zip(data["local_frames"], data["times"]))
        local_time = data["times"]
        regional_mean = data["regional_mean"]
        dff_min, dff_max = data["dff_limits"]

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.05,
            "savefig.facecolor": "white",
            "text.color": "#202932",
            "axes.labelcolor": "#202932",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    symbol_font = use_symbol()
    delta_f = inline_greek("Δ") + "F/F"
    fit_color = "#116676"
    unused_color = "#3b454b"
    gap_color = "#a84c23"
    gap_fill = "#f5e7df"
    curve_colors = ("#137f86", "#4068a5", "#ad651b")
    raw_norm = Normalize(*raw_limits)
    dff_norm = TwoSlopeNorm(vcenter=0, vmin=dff_min, vmax=dff_max)

    fig = plt.figure(figsize=(6.48, 4.41))
    fig.text(0.13, 0.963, "a", fontsize=8 * 6.48 / 6.45, weight="bold")
    fig.text(0.157, 0.963, "H4 imaging interruption", fontsize=9, weight="bold")
    sheet = fig.add_gridspec(
        2,
        6,
        left=0.132,
        right=0.923,
        top=0.873,
        bottom=0.445,
        hspace=0.10,
        wspace=0.062,
    )

    fig.text(
        0.118,
        0.772,
        "Recorded\nintensity",
        ha="right",
        va="center",
        fontsize=8,
        weight="bold",
    )
    fig.text(
        0.118,
        0.544,
        "Estimated\n" + delta_f,
        ha="right",
        va="center",
        fontsize=8,
        weight="bold",
    )
    for col, f in enumerate(DISPLAY_FRAMES):
        if f in FIT_FRAMES:
            label, color = "Fit", fit_color
        elif f in UNUSED_FRAMES:
            label, color = "Withheld", unused_color
        else:
            label, color = "Excluded", gap_color

        source_ax = fig.add_subplot(sheet[0, col])
        estimate_ax = fig.add_subplot(sheet[1, col])
        source_ax.imshow(raw[f], cmap="gray", norm=raw_norm, interpolation="nearest")
        image = estimate_ax.imshow(
            maps[f], cmap="RdBu_r", norm=dff_norm, interpolation="nearest"
        )
        source_ax.set_title(f"{f} · {label}", fontsize=8.1, color=color, pad=2.5)
        for ax in (source_ax, estimate_ax):
            ax.set_axis_off()
            if f in EXCLUDED_FRAMES:
                ax.add_patch(
                    Rectangle(
                        (-0.5, -0.5),
                        CROP_SIDE,
                        CROP_SIDE,
                        fill=False,
                        edgecolor=gap_color,
                        linewidth=1.25,
                    )
                )
        if col == 0:
            scale = 200 / pixel_um
            right = CROP_SIDE - 7
            scale_y = CROP_SIDE - 10
            source_ax.plot(
                [right - scale, right], [scale_y, scale_y], color="white", lw=1.5
            )
            source_ax.text(
                right, scale_y - 3, "200 µm", color="white", ha="right", fontsize=8
            )
            wound = (WOUND_X - CROP_X, WOUND_Y - CROP_Y)
            estimate_ax.plot(*wound, marker="+", color="#263847", ms=7, mew=1.1)

    cax = fig.add_axes([0.934, 0.468, 0.014, 0.145])
    cb = fig.colorbar(image, cax=cax, ticks=[-0.1, 0, 0.3, 0.6])
    cb.ax.tick_params(labelsize=8, length=2, pad=1.6, width=1.05)

    fig.text(0.13, 0.401, "b", fontsize=8 * 6.48 / 6.45, weight="bold")
    fig.text(0.157, 0.401, "Fluorescence by wound distance", fontsize=9, weight="bold")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color="#41515d",
                marker="o",
                linestyle="none",
                label="Fitted observation",
                ms=4.5,
                mew=1.05,
            ),
            Line2D(
                [],
                [],
                color="#41515d",
                marker="o",
                markerfacecolor="white",
                linestyle="none",
                label="Withheld observation",
                ms=4.5,
                mew=1.05,
            ),
            Line2D([], [], color="#41515d", lw=1.35, label="Product estimate"),
            Rectangle((0, 0), 1, 1, color=gap_fill, linewidth=1.05, label="Excluded interval"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.127, 0.379),
        borderaxespad=0,
        frameon=False,
        ncol=4,
        columnspacing=0.85,
        handlelength=1.1,
        fontsize=8,
    )

    gap_start = (time_by_frame[30] + time_by_frame[31]) / 2
    gap_end = (time_by_frame[34] + time_by_frame[35]) / 2

    # Intersect line segments with the shading edges so the visual distinction
    # between fitted and excluded times exactly follows the defined interval.
    plot_times = np.sort(np.hstack((local_time, gap_start, gap_end)))
    inside = (plot_times >= gap_start) & (plot_times <= gap_end)
    left = plot_times <= gap_start
    right = plot_times >= gap_end
    grid = fig.add_gridspec(
        1, 3, left=0.132, right=0.923, top=0.284, bottom=0.114, wspace=0.18
    )
    for j, (lo, hi) in enumerate(ANNULI_UM):
        ax = fig.add_subplot(grid[0, j])
        original_trace = regional_mean[:, j]
        trace = np.interp(plot_times, local_time, original_trace)
        color = curve_colors[j]
        ax.axvspan(gap_start, gap_end, color=gap_fill, linewidth=1.05, zorder=0)
        for use, style in [(left, "-"), (inside, "--"), (right, "-")]:
            ax.plot(plot_times[use], trace[use], linestyle=style, color=color, lw=1.45)
        for group, face in [(FIT_FRAMES, color), (UNUSED_FRAMES, "white")]:
            ax.scatter(
                [time_by_frame[f] for f in group],
                [measured[f][j] for f in group],
                s=16,
                facecolors=face,
                edgecolors=color,
                linewidths=1.05,
                zorder=4,
                clip_on=False,
            )
        ax.set_xlim(time_by_frame[FIT_FRAMES[0]] - 1, time_by_frame[FIT_FRAMES[1]] + 1)
        ax.set_ylim(-0.02, 0.230)
        ax.set_xticks([15, 20, 25, 30, 35])
        ax.set_yticks([0, 0.1, 0.2])
        ax.set_title(f"{lo}–{hi} µm", fontsize=8.4, pad=3)
        ax.grid(axis="y", color="#dbe0e3", lw=1.05)
        ax.tick_params(labelsize=8, pad=2, length=2, width=1.05)
        if j == 0:
            ax.set_ylabel("Mean " + delta_f, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        if j == 1:
            ax.set_xlabel("Time from source frame 20 (s)", fontsize=8)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"Figure2_real_interruption.{ext}", dpi=430)
    plt.close(fig)
    finish_svg(output_dir / 'Figure2_real_interruption.svg')
    release_symbol(symbol_font)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out", type=Path, default=ROOT / "figures")
    render(parser.parse_args().output_dir)
