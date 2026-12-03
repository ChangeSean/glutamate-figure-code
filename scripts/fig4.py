"""Render the analytical diffusion comparison from the frozen runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WIDTH_MM = 164
HEIGHT_MM = 116
EXPORT_DPI = 450
MIN_STROKE_PT = 1.05
PANEL_PT = 8 * WIDTH_MM / 163.83
INK = "#253841"
METHODS = ("product", "traditional", "copinn", "spinn", "cwp")
LABELS = ("Product", "PINN", "CoPINN", "SPINN", "CWP")
COLORS = ("#A64121", "#687f97", "#408979", "#9d557b", "#745e9c")
PRODUCT_MARKER = "D"


def read_scores():
    columns = ("field_L2_pct", "gradient_L2_pct", "time_derivative_L2_pct")
    with (DATA / "fig4_errors.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scores = {}
    for method in METHODS:
        selected = sorted((row for row in rows if row["method"] == method),
                          key=lambda row: int(row["seed"]))
        if [int(row["seed"]) for row in selected] != list(range(5)):
            raise ValueError(f"{method} must have seeds 0 through 4")
        scores[method] = np.asarray([[float(row[key]) for key in columns] for row in selected])
    return scores


def panel_label(axis, letter, title):
    line_span = 9.2 / (axis.get_position().height * axis.figure.get_figheight() * 72)
    letter_y = 1.08 + (len(title.splitlines()) - 1) * line_span
    axis.text(0, letter_y, letter, fontsize=PANEL_PT, weight="bold", ha="left", va="bottom", transform=axis.transAxes)
    axis.text(.11, 1.08, title, ha="left", va="bottom", transform=axis.transAxes)


def draw_physical(figure, data):
    left = figure.add_axes([.080, .612, .195, .275])
    center = figure.add_axes([.349, .612, .195, .275])
    cax = figure.add_axes([.572, .612, .012, .275])
    profile = figure.add_axes([.749, .612, .228, .275])
    upper = max(float(data["reference"].max()), float(data["prediction"].max()))
    xy = data["xy_um"]
    for axis, letter, title, values, gradient in (
        (left, "a", "Analytical field\nand flux", data["reference"], data["reference_gradient"]),
        (center, "b", "Product field\nand flux", data["prediction"], data["predicted_gradient"]),
    ):
        image = axis.imshow(
            values, origin="lower", extent=(-600, 600, -600, 600),
            cmap="magma", vmin=0, vmax=upper, interpolation="antialiased",
        )
        flux = -116 * gradient
        arrows = axis.quiver(
            xy[:, 0], xy[:, 1], flux[:, 0], flux[:, 1], color="cyan",
            angles="xy", scale_units="xy", scale=.0005, width=.0118,
            headwidth=2.4, headlength=2.6, headaxislength=2.2,
        )
        key = axis.quiverkey(
            arrows, .68, .945, .05, "0.05 a.u. µm/s", labelpos="S",
            fontproperties={"size": 8},
        )
        key.text.set_color("white")
        axis.set(xlabel="x (µm)", xticks=(-500, 0, 500), yticks=(-500, -250, 0, 250, 500))
        panel_label(axis, letter, title)

    left.set_ylabel("y (µm)", labelpad=2)
    figure.colorbar(image, cax=cax, ticks=[0, .05, .10], format="%.2f", label="Field amplitude")
    cax.yaxis.labelpad = 3
    x = np.linspace(-600, 600, 129)
    for time_s, reference, predicted, color in zip(
        data["profile_times_s"], data["reference_profiles"], data["predicted_profiles"],
        ("#b87735", "#00858b", "#627b9b")
    ):
        profile.plot(x, reference, ls=":", c=color, lw=1.2)
        profile.plot(x, predicted, c=color, lw=1.2, label=f"{time_s:.0f} s")
    profile.legend(loc="upper right", frameon=False, borderpad=.15, handlelength=1.1,
                   handletextpad=.45, labelspacing=.32)
    profile.set(xlabel="x (µm)", ylabel="Amplitude", xticks=(-500, 0, 500))
    profile.yaxis.labelpad = 2
    panel_label(profile, "c", "Central profiles\nDotted reference")
    profile.spines[["top", "right"]].set_visible(False)


def draw_errors(figure, scores):
    offsets = np.linspace(-.22, .22, 5)
    ticks = np.array([1, 2, 5, 10, 20, 50, 100])
    axes = [figure.add_axes([x, .175, .247, .292]) for x in (.085, .393, .710)]
    for column, (axis, letter, title) in enumerate(zip(
        axes, "def", ("Field value", "Spatial gradient", "Time derivative")
    )):
        values = np.concatenate([a[:, column] for a in scores.values()])
        minimum, maximum = values.min() * .82, values.max() * 1.17
        axis.set(yscale="log", ylim=(minimum, maximum), xlim=(-.43, 4.44))
        axis.yaxis.set_major_locator(FixedLocator(ticks[(ticks > minimum) & (ticks < maximum)]))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dbe2e4", linewidth=MIN_STROKE_PT)
        for position, (method, color) in enumerate(zip(METHODS, COLORS)):
            results = scores[method][:, column]
            axis.hlines(results.mean(), position - .34, position + .34, color=INK, linewidth=1.25, zorder=2)
            marker = PRODUCT_MARKER if method == "product" else "o"
            axis.scatter(position + offsets, results, s=22, color=color, marker=marker,
                         edgecolor="white", linewidth=MIN_STROKE_PT, zorder=3)
        panel_label(axis, letter, title)
        axis.set_xticks(range(len(METHODS)), LABELS)
        axis.tick_params(axis="x", length=0, pad=5, labelrotation=30)
        for label in axis.get_xticklabels():
            label.set_ha("right")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Relative L2 (%)", labelpad=3)
    legend = [
        Line2D([], [], linestyle="none", marker="o", color="#5f6d73", markersize=4.5, markeredgewidth=MIN_STROKE_PT,
               label="One training seed"),
        Line2D([], [], color=INK, lw=1.25, label="Mean across five seeds"),
    ]
    figure.legend(handles=legend, ncol=2, loc="lower center", bbox_to_anchor=(.53, .035),
                  borderaxespad=0, frameon=False, columnspacing=1.6, handlelength=1.4)


METRICS = ("field_L2_percent", "gradient_L2_percent", "time_derivative_L2_percent")


def draw_gap_comparison(figure, comparison, ink, product_color, product_marker, height_mm):
    assert comparison["gap_seconds"] == [70.0, 130.0]
    assert comparison["gap_point_count"] == 5707
    assert len(comparison["observed_frames"]) == 12
    scores = comparison["scores"]
    methods = ("Linear", "PCHIP", "Product")
    colors = ("#68747c", "#546896", product_color)
    positions = (.085, .393, .710)
    titles = ("Field value", "Spatial gradient", "Time derivative")
    ticks_by_metric = ((0, 2, 4, 6, 8), (0, 4, 8, 12, 16), (0, 8, 16, 24, 32))
    figure.text(.085, 49 / height_mm, "Analytical gap  ·  70–130 s  ·  12 observed frames",
                fontsize=9, weight="bold", va="center")
    for x, title, letter, metric, ticks in zip(positions, titles, "ghi", METRICS, ticks_by_metric):
        axis = figure.add_axes([x, 9 / height_mm, .247, 31 / height_mm])
        seeds = np.array([row[metric] for row in comparison["product_seeds"]])
        assert len(seeds) == 5
        np.testing.assert_allclose(seeds.mean(), scores["product"][metric]["mean"])
        means = (scores["linear"][metric], scores["pchip"][metric], seeds.mean())
        axis.set_ylim(ticks[0], ticks[-1])
        axis.set_xlim(-.45, 2.45)
        axis.set_yticks(ticks)
        axis.set_xticks(range(3), methods)
        axis.tick_params(axis="x", length=0, pad=5)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dbe2e4", linewidth=MIN_STROKE_PT)
        axis.spines[["top", "right"]].set_visible(False)
        axis.text(0, 1.07, letter, transform=axis.transAxes, fontsize=PANEL_PT, weight="bold", va="bottom")
        axis.text(.11, 1.07, title, transform=axis.transAxes, va="bottom")
        if letter == "g":
            axis.set_ylabel("Relative L2 (%)", labelpad=3)
        axis.scatter((0, 1), means[:2], s=27, color=colors[:2], edgecolor="white", linewidth=MIN_STROKE_PT, zorder=3)
        axis.hlines(means[2], 1.68, 2.32, color=ink, linewidth=1.25, zorder=2)
        axis.scatter(2 + np.linspace(-.22, .22, 5), seeds, s=23, color=product_color,
                     marker=product_marker, edgecolor="white", linewidth=MIN_STROKE_PT, zorder=3)
        for pos, mean in enumerate(means):
            label_y = mean if pos != 2 else seeds.max()
            axis.annotate(f"{mean:.2f}%", (pos, label_y), xytext=(0, 5),
                          textcoords="offset points", ha="center", va="bottom",
                          color=ink if pos != 2 else product_color, fontsize=8)
        if letter in "hi":
            reduction = 100 * (1 - means[2] / means[1])
            axis.text(.98, .92, f"{reduction:.0f}% lower vs PCHIP", transform=axis.transAxes,
                      ha="right", va="top", weight="bold", color=product_color, fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    result = DATA / "fig4_analytical_gap.json"
    comparison = json.loads(result.read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#48545d", "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": MIN_STROKE_PT, "xtick.major.width": MIN_STROKE_PT, "ytick.major.width": MIN_STROKE_PT,
        "xtick.major.size": 2.3, "ytick.major.size": 2.3,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    extra_mm = 48
    section_gap_mm = 6
    expanded_mm = HEIGHT_MM + extra_mm + section_gap_mm
    figure = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    with np.load(DATA / "fig4_fields.npz") as fields:
        draw_physical(figure, fields)
    draw_errors(figure, read_scores())
    positions = [axis.get_position(original=True).frozen() for axis in figure.axes]
    figure.set_size_inches(WIDTH_MM / 25.4, expanded_mm / 25.4)
    for index, (axis, pos) in enumerate(zip(figure.axes, positions, strict=True)):
        offset = extra_mm + (section_gap_mm if index < 4 else 0)
        axis.set_position([pos.x0, (pos.y0 * HEIGHT_MM + offset) / expanded_mm,
                           pos.width, pos.height * HEIGHT_MM / expanded_mm])
    figure.text(.085, 112 / expanded_mm, "Standard sampling  ·  12 observed frames",
                fontsize=9, weight="bold", va="center")
    figure.legends[0].set_bbox_to_anchor((.53, 54.5 / expanded_mm))
    draw_gap_comparison(figure, comparison, INK, COLORS[0],
                        PRODUCT_MARKER, expanded_mm)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        figure.savefig(args.output_dir / f"Figure4_physical_state.{extension}",
                       dpi=EXPORT_DPI, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
