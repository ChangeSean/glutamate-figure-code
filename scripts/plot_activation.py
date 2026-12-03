"""Regenerate the activation figure from its frozen seed-level values."""
import argparse
import json
import os
os.environ.setdefault("SOURCE_DATE_EPOCH", "1796256000")
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

SOURCE = Path(__file__).resolve().parent.parent / "data/supplementary/activation.json"
VARIANTS = ["trainable_cauchy", "fixed_cauchy", "fixed_scale_tanh"]
MOVIES = ["diffusion_gaussian", "local_AE_2", "local_H_3"]
TITLES = ["Analytical diffusion", "AE2", "H3"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert len(rows) == 33
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.linewidth": 1,
        "lines.linewidth": 1,
        "lines.markeredgewidth": 1,
        "xtick.minor.width": 1,
        "ytick.minor.width": 1,
        "svg.hashsalt": "glutamate-s2-publication-20261203",
        "xtick.major.width": 1,
        "ytick.major.width": 1,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.4), layout="constrained")
    for index, (ax, movie, title) in enumerate(zip(axes, MOVIES, TITLES)):
        groups = [
            [row["relative_L2_percent"] for row in rows if row["movie"] == movie and row["variant"] == variant]
            for variant in VARIANTS
        ]
        assert [len(g) for g in groups] == ([5] * 3 if index == 0 else [3] * 3)
        ax.boxplot(groups, boxprops={"linewidth": 1}, medianprops={"linewidth": 1}, whiskerprops={"linewidth": 1}, capprops={"linewidth": 1}, flierprops={"markeredgewidth": 1}, tick_labels=["Trainable\nCauchy", "Fixed\nCauchy", "Fixed-scale\ntanh"])
        for j, values in enumerate(groups, start=1):
            ax.scatter(np.full(len(values), j), values, s=14, linewidths=1, color="#008b9c", alpha=.7, zorder=4)
        ax.set_title(chr(97 + index), loc="left", fontweight="bold")
        ax.set_title(title)
        ax.set_ylabel("Held relative L2 error (%)")
        if index == 0:
            ax.set_yscale("log")
            ax.set_yticks([.5, 1, 2, 5])
            ax.yaxis.set_major_formatter(ScalarFormatter())
        else:
            ax.set_ylim(0, 16)
            ax.set_yticks([0, 4, 8, 12, 16])
        ax.spines[["top", "right"]].set_visible(False)
    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(args.output.with_suffix(ext), dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
