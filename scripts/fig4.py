"""Render the analytical diffusion comparison from the frozen runs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASENAME = "Figure4_physical_state"
WIDTH_MM = 164
HEIGHT_MM = 116
EXPORT_DPI = 450
INK = "#253841"
METHODS = ("product", "traditional", "copinn", "spinn", "cwp")
LABELS = ("Product", "PINN", "CoPINN", "SPINN", "CWP")
COLORS = ("#0b7982", "#687f97", "#408979", "#9d557b", "#745e9c")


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
    axis.text(0, letter_y, letter, weight="bold", ha="left", va="bottom", transform=axis.transAxes)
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
            angles="xy", scale_units="xy", scale=.0005, width=.004,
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
        axis.grid(axis="y", color="#dbe2e4", linewidth=1)
        for position, (method, color) in enumerate(zip(METHODS, COLORS)):
            results = scores[method][:, column]
            axis.hlines(results.mean(), position - .34, position + .34, color=INK, linewidth=1.25, zorder=2)
            axis.scatter(position + offsets, results, s=16, color=color,
                         edgecolor="white", linewidth=.38, zorder=3)
        panel_label(axis, letter, title)
        axis.set_xticks(range(len(METHODS)), LABELS)
        axis.tick_params(axis="x", length=0, pad=5, labelrotation=30)
        for label in axis.get_xticklabels():
            label.set_ha("right")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Relative L2 (%)", labelpad=3)
    legend = [
        Line2D([], [], linestyle="none", marker="o", color="#5f6d73", markersize=4.5,
               label="One training seed"),
        Line2D([], [], color=INK, lw=1.25, label="Mean across five seeds"),
    ]
    figure.legend(handles=legend, ncol=2, loc="lower center", bbox_to_anchor=(.53, .035),
                  borderaxespad=0, frameon=False, columnspacing=1.6, handlelength=1.4)


def draw(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#48545d", "xtick.color": INK,
        "ytick.color": INK, "axes.linewidth": 1, "xtick.major.width": 1,
        "ytick.major.width": 1, "xtick.major.size": 2.3, "ytick.major.size": 2.3,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    with np.load(DATA / "fig4_fields.npz") as fields:
        draw_physical(figure, fields)
    draw_errors(figure, read_scores())
    for extension in ("png", "pdf", "svg"):
        figure.savefig(output_dir / f"{BASENAME}.{extension}", dpi=EXPORT_DPI, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    draw(parser.parse_args().output_dir)
