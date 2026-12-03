"""Render Figure 5 with time-to-target and seed status on separate scales."""
import argparse
import json
from pathlib import Path

SOURCE_DATA = Path(__file__).resolve().parents[1] / "data" / "fig5_efficiency.json"
METHODS = ("product", "traditional", "copinn", "spinn", "cwp")
SHORT = ("Product", "PINN", "CoPINN", "SPINN", "CWP")
LABELS = ("Product compleX-PINN", "PINN", "CoPINN", "SPINN", "CWP-PINN")
COLORS = ("#A64121", "#657e9b", "#51a48e", "#ac557f", "#7c65ae")
PRODUCT_MARKER = "D"
MIN_STROKE_PT = 1.05
PANEL_PT = 8 * (6.48 * 25.4) / 163.83


def draw_target_panel(fig, values, seed_count, np):
    target = fig.add_axes([.170, .172, .211, .237])
    status = fig.add_axes([.393, .172, .162, .237], sharey=target)
    fig.text(.095, .43863, "d  Time to 2% simulated error",
             fontsize=PANEL_PT, fontweight="bold")

    target.set_xscale("log")
    target.set_xlim(1.45, 22)
    target.set_ylim(4.5, -.7)
    target.set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    target.minorticks_off()
    target.set_yticks(range(len(METHODS)), SHORT)
    target.tick_params(axis="y", length=0, pad=5, labelsize=8, colors="#27303a")
    target.tick_params(axis="x", length=2.5, pad=2, labelsize=8, colors="#27303a")
    target.set_xlabel("Time to target (s, log scale)", labelpad=3, fontsize=8.2)
    target.set_axisbelow(True)
    target.grid(axis="x", color="#e0e5e9", linewidth=MIN_STROKE_PT)
    for spine in ["top", "right", "left"]:
        target.spines[spine].set_visible(False)
    target.spines["bottom"].set_linewidth(MIN_STROKE_PT)
    target.spines["bottom"].set_color("#68737e")

    status.set_xlim(0, 1)
    status.set_axis_off()
    status.text(.105, 1.035, "Seeds at target", transform=status.transAxes,
                fontsize=8, fontweight="bold", color="#364350")
    status.plot([.00, .00], [-.53, 4.35], color="#d8dfe5",
                linewidth=MIN_STROKE_PT, clip_on=False)

    for row, (method, color) in enumerate(zip(METHODS, COLORS)):
        marker = PRODUCT_MARKER if method == "product" else "o"
        times = values[method]["target2_times"]
        count = len(times)
        if count:
            ordered_times = np.sort(times)
            row_offsets = np.linspace(-.19, .19, count)
            target.vlines(np.median(times), row - .30, row + .30,
                          color="#22323b", linewidth=1.4, zorder=3)
            target.scatter(ordered_times, row + row_offsets, color=color, s=19, marker=marker,
                           edgecolors="white", linewidths=MIN_STROKE_PT, zorder=4)
        status.text(.105, row, f"{count}/{seed_count}", va="center", fontsize=8,
                    color="#27303a", fontweight="bold")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, width=MIN_STROKE_PT, length=2.4, pad=2.1)
    ax.grid(axis="y", color="#e9edef", lw=MIN_STROKE_PT, zorder=0)


def draw(plot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    source = json.loads(SOURCE_DATA.read_text(encoding="utf8"))
    values = source["data"]
    seed_count = source["panel_D"]["seed_count"]
    reached = {method: len(values[method]["target2_times"]) for method in METHODS}
    assert reached == source["panel_D"]["seeds_reaching"]
    plot.mkdir(exist_ok=True, parents=True)

    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": MIN_STROKE_PT,
                         "xtick.major.width": MIN_STROKE_PT, "ytick.major.width": MIN_STROKE_PT,
                         "patch.linewidth": MIN_STROKE_PT,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(6.48, 4.27))
    axes = [fig.add_axes([x, .624, .228, .274]) for x in [.095, .425, .755]]
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        result = values[method]
        marker = PRODUCT_MARKER if method == "product" else "o"
        axes[0].bar(i, result["parameters"], color=color, width=.70, zorder=2)
        axes[1].scatter(result["simulation_training_s"], result["simulation_L2"],
                        s=40, c=color, marker=marker, linewidths=MIN_STROKE_PT, zorder=4)
        axes[2].scatter(result["real_training_s"], result["real_L2"],
                        s=40, c=color, marker=marker, linewidths=MIN_STROKE_PT, zorder=4)

    axes[0].set_title("a  Neural parameters", loc="left", fontsize=PANEL_PT,
                      fontweight="bold", pad=8)
    axes[0].set_ylabel("Parameters (×10³)", fontsize=8)
    axes[0].set_yticks([0, 20000, 40000], ["0", "20", "40"])
    axes[0].set_xticks(range(5), SHORT, rotation=28)
    for ax, title in [(axes[1], "b  Simulation accuracy"), (axes[2], "c  Image agreement")]:
        ax.set_title(title, loc="left", fontsize=PANEL_PT, fontweight="bold", pad=8)
        ax.set_xlabel("Training time (s)", fontsize=8)
        ax.set_ylabel("Whole-held L2 (%)", fontsize=8)
        ax.margins(.08)
    for ax in axes:
        style(ax)

    draw_target_panel(fig, values, seed_count, np)
    prediction = fig.add_axes([.625, .17, .355, .245])
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        costs = values[method]["final_prediction_calibration_s"]
        prediction.bar(i, np.mean(costs), color=color, zorder=2, width=.68)
        prediction.scatter(i + np.linspace(-.12, .12, len(costs)), costs,
                           c="black", s=9, linewidths=MIN_STROKE_PT, zorder=4)
    prediction.set_title("e  Prediction + static calibration", loc="left", fontsize=PANEL_PT,
                         fontweight="bold", pad=8)
    prediction.set_ylabel("Time (s)", fontsize=8)
    prediction.set_ylim(0, .067)
    prediction.set_xticks(range(5), SHORT)
    style(prediction)
    fig.legend(handles=[Patch(color=color, label=label)
                        for color, label in zip(COLORS, LABELS)],
               loc="center", bbox_to_anchor=(.52, .042), ncol=3, frameon=False,
               fontsize=8.1, columnspacing=1., handlelength=1.5)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(plot / f"Figure5_efficiency.{ext}", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    draw(parser.parse_args().output_dir)
