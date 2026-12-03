"""Render the wound-centred regional validation from the frozen predictions."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
import numpy as np

from symbol_greek import finish_svg, greek, inline_greek, release_symbol, use_symbol

ROOT = Path(__file__).resolve().parents[1]
DELTA_F = inline_greek("Δ") + "F/F"
WIDTH_MM = 164
HEIGHT_MM = WIDTH_MM * (4.22 / 7.28)
BASENAME = "Figure3_regional_dynamics"
FIGURE_DPI = 450
MOVIES = ("AE2", "H3")
colors = ("#00777e", "#436b9a", "#a86418")
annuli = ("0–100 µm", "100–200 µm", "200–300 µm")
gap_color = "#e6e8eb"


def draw_wound(ax, movie):
    observed = movie["observed_image"]
    wound = movie["wound"]
    pixel = movie["pixel"]
    ax.imshow(
        observed,
        cmap="gray",
        vmin=np.nanpercentile(observed, 1),
        vmax=np.nanpercentile(observed, 99),
    )
    for radius, col in zip((100, 200, 300), colors):
        ax.add_patch(plt.Circle(wound, radius / pixel, fill=False, color=col, lw=1.05))
    ax.add_patch(plt.Circle(wound, 6, fill=False, color="white", lw=1.05, ls="--"))
    outline = [pe.withStroke(linewidth=1.3, foreground="black")]
    ax.plot(*wound, marker="+", c="white", ms=4.8, mew=1.05, path_effects=outline)
    bar = 200 / pixel
    ax.plot([27, 27 + bar], [117, 117], color="white", lw=1.3)
    ax.text(
        27 + bar / 2,
        108,
        "200 µm",
        ha="center",
        color="white",
        fontsize=8,
        path_effects=outline,
    )
    ax.set_axis_off()


def draw_maps(axes, bar_axis, movie):
    times = movie["times"]
    radius = movie["radius"]
    radial = movie["radial_maps"]
    limits = (
        min(float(np.nanmin(a)) for a in radial),
        max(float(np.nanmax(a)) for a in radial),
    )
    for j, (ax, matrix) in enumerate(zip(axes, radial)):
        rendered = ax.pcolormesh(
            times,
            radius,
            matrix.T,
            shading="auto",
            cmap="magma",
            vmin=limits[0],
            vmax=limits[1],
            rasterized=True,
        )
        ax.set(
            xlim=(0, movie["window"]), xticks=[0, 50, 100, 150], yticks=[100, 200, 300]
        )
        if j == 0:
            ax.set_ylabel("Radius (µm)")
        else:
            ax.tick_params(axis="y", labelleft=False)
    scale = axes[0].figure.colorbar(rendered, cax=bar_axis)
    scale.locator = matplotlib.ticker.MaxNLocator(nbins=3)
    scale.update_ticks()
    scale.ax.tick_params(labelsize=8, length=2.0, pad=1.5)
    scale.ax.set_title(DELTA_F, fontsize=8, pad=3)


def draw_curves(ax, movie):
    t = movie["times"]
    curves = movie["curves"]
    measured = movie["reference"]
    gap = movie["within_gap"]
    ax.axvspan(*movie["gap"], facecolor=gap_color, zorder=0)
    ax.grid(axis="y", color="#e0e3e5", lw=1.05, zorder=0)
    for i, col in enumerate(colors):
        ax.fill_between(
            t,
            curves.min(0)[:, i],
            curves.max(0)[:, i],
            color=col,
            lw=0,
            alpha=0.18,
            zorder=1,
        )
        ax.plot(t, curves.mean(0)[:, i], color=col, lw=1.05, zorder=2)
        ax.scatter(
            t[~gap],
            measured[~gap, i],
            facecolors="none",
            edgecolors=col,
            alpha=0.63,
            linewidths=1.05,
            s=4.4,
            zorder=4,
            clip_on=False,
        )
        ax.scatter(
            t[gap],
            measured[gap, i],
            facecolors="white",
            edgecolors=col,
            linewidths=1.05,
            s=7.4,
            zorder=5,
            clip_on=False,
        )
    ax.set(xlim=(0, movie["window"]), xticks=[0, 40, 80, 120, 160], ylabel="Mean " + DELTA_F)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))


def render(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.05,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "xtick.major.width": 1.05,
            "ytick.major.width": 1.05,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    symbol_font = use_symbol()
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    columns = (
        (0.024, 0.148, "Wound regions"),
        (0.247, 0.132, "Measured map"),
        (0.416, 0.132, "Product map"),
        (0.706, 0.267, "Regional fluorescence"),
    )
    for left, width, title in columns:
        fig.text(left + width / 2, 0.953, title, ha="center", va="center")
    fig.text(0.61, 0.123, "Window time (s)", ha="center", va="center")

    for i, label in enumerate(MOVIES):
        with np.load(ROOT / "data" / f"fig3_{label.lower()}.npz") as data:
            record = dict(data)
        bottom = 0.580 - 0.390 * i
        height = 0.276
        wound_ax, measured_ax, product_ax, curve_ax = [
            fig.add_axes([left, bottom, width, height]) for left, width, _ in columns
        ]
        bar_ax = fig.add_axes([0.571, bottom, 0.009, height])
        draw_wound(wound_ax, record)
        draw_maps((measured_ax, product_ax), bar_ax, record)
        draw_curves(curve_ax, record)
        wound_ax.set_anchor("N")
        label_y = bottom + height + 0.026
        fig.text(0.024, label_y, "ab"[i], va="bottom", weight="bold", fontsize=8 * WIDTH_MM / 163.83)
        fig.text(0.057, label_y, label, va="bottom", weight="bold")
        pos = bar_ax.get_position()
        bar_ax.set_position(
            [pos.x0, pos.y0 + pos.height * 0.10, pos.width, pos.height * 0.80]
        )
    semantic = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            mfc="white",
            mec="#333b42",
            mew=1.05,
            ms=3.9,
            label="Withheld measurement",
        ),
        Line2D([], [], color="#333b42", lw=1.2, label="Product mean"),
        Patch(facecolor="#8297ac", alpha=0.41, linewidth=0, label="Seed range"),
        Patch(facecolor=gap_color, linewidth=0, label="Scoring interval"),
    ]
    radial = [
        Line2D([], [], color=col, lw=1.5, label=label)
        for col, label in zip(colors, annuli)
    ]
    fig.legend(
        handles=semantic,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.002),
        frameon=False,
        fontsize=8,
        columnspacing=1.15,
        handlelength=1.35,
    )
    fig.legend(
        handles=radial,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.046),
        frameon=False,
        fontsize=8,
        columnspacing=1.5,
        handlelength=1.35,
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{BASENAME}.{ext}", dpi=FIGURE_DPI)
    plt.close(fig)
    finish_svg(output_dir / 'Figure3_regional_dynamics.svg')
    release_symbol(symbol_font)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out", type=Path, default=ROOT / "figures")
    render(parser.parse_args().output_dir)
