"""Reproduce the eight supplementary figures from their frozen plotting inputs."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import ScalarFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "supplementary"
FILES = {
    "S1": "S1_AE2_sparse_errors", "S2": "S2_AE2_gap_errors",
    "S3": "S3_H3_sparse_errors", "S4": "S4_H3_gap_errors",
    "S5": "S5_long_gaps", "S6": "S6_implementation_control",
    "S7": "S7_activation_confirmation", "S8": "S8_H8_motion",
}
METHODS = ("product", "traditional", "copinn", "spinn", "cwp")
LABELS = ("Product compleX-PINN", "PINN (2019)", "CoPINN (2025)", "SPINN (2023)", "CWP-PINN (2026)")
COLORS = ("#00858b", "#657c96", "#56a28b", "#a75881", "#7c65a6")
MOVIES = ("local_AE_2", "local_H_3")
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def error_maps(index):
    """Mean of the three absolute errors at four prespecified held times (S1–S4)."""
    movie = MOVIES[(index - 1) // 2]
    gap = index in (2, 4)
    condition = "gap30_mid" if gap else "clean"
    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("#eee")
    fig, axes = plt.subplots(5, 4, figsize=(10, 13))
    fig.subplots_adjust(left=.23, right=.9, top=.94, bottom=.07, hspace=.12, wspace=.04)
    with np.load(DATA / f"{movie}_{condition}.npz") as data:
        mask = data["mask"]
        errors = data["absolute_error"]
        for row, label in enumerate(LABELS):
            for col, seconds in enumerate(data["seconds"]):
                ax = axes[row, col]
                values = np.full(mask.shape, np.nan)
                values[mask] = errors[row, col]
                im = ax.imshow(values, cmap=cmap, vmin=0, vmax=float(data["shared99"]))
                ax.set(xticks=[], yticks=[])
                if row == 0:
                    ax.set_title(f"{seconds:.1f} s", fontsize=9)
            axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=10)
    fig.colorbar(im, cax=fig.add_axes([.92, .09, .015, .8]), extend="max", label="Absolute error (ΔF/F)")
    name = movie.replace("local_", "").replace("_", "")
    gap_note = "30% central gap | " if gap else ""
    fig.suptitle(f"{name} | 12 observations | {gap_note}shared 99th-percentile scale")
    fig.set_size_inches(7.4, 13 * 7.4 / 10)
    for text in fig.findobj(Text):
        text.set_fontsize(max(9.3, text.get_fontsize()))
    return fig


def long_gaps():
    rows = json.loads((DATA / "long_gaps.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.2), layout="constrained")
    for col, movie in enumerate(MOVIES):
        for method, label, color in zip(METHODS, LABELS, COLORS):
            values = next(r for r in rows if r["movie"] == movie and r["method"] == method)
            for row, metric in enumerate(("gap", "core")):
                ax = axes[row, col]
                g = values[metric]
                ax.plot([30, 40, 50], g["mean"], "o-", c=color, label=label, ms=3)
                ax.fill_between([30, 40, 50], g["min"], g["max"], color=color, alpha=.1)
                ax.set(xlabel="Central gap (%)", xticks=[30, 40, 50],
                       ylabel="Gap L2 (%)" if row == 0 else "Common central-core L2 (%)",
                       title=movie.removeprefix("local_") if row == 0 else None)
                ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Preserve the published legend column positions when typesetting the short label.
    labels[1] = "Traditional PINN (2019)"
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def fusion_control():
    data = json.loads((DATA / "fusion_time.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    ax.bar([0, 1], [data["native_complete_training_s"], data["fused_cold_training_s"]],
           color=["#98bfc1", COLORS[0]])
    ax.set(title="Separate implementation control: AE2, 12 observations", ylabel="Training time (s)",
           xticks=[0, 1], xticklabels=["Native closed derivatives\n+ CUDA Graph", "Fused closed derivatives\n+ CUDA Graph"])
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def activation():
    rows = json.loads((DATA / "activation.json").read_text())
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "axes.linewidth": 1, "xtick.major.width": 1, "ytick.major.width": 1})
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.4), layout="constrained")
    for index, (ax, movie, title) in enumerate(zip(axes, ("diffusion_gaussian", *MOVIES),
                                                   ("Analytical diffusion", "AE2", "H3"))):
        groups = [[r["relative_L2_percent"] for r in rows if r["movie"] == movie and r["variant"] == v]
                  for v in ("trainable_cauchy", "fixed_cauchy", "fixed_scale_tanh")]
        ax.boxplot(groups, tick_labels=["Trainable\nCauchy", "Fixed\nCauchy", "Fixed-scale\ntanh"])
        for j, values in enumerate(groups, start=1):
            ax.scatter(np.full(len(values), j), values, s=14, color="#008b9c", alpha=.7, zorder=4)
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
    return fig


def motion():
    with np.load(DATA / "H8_motion.npz") as data:
        frames = data["frames"]
        nframes = len(frames)
        raw = data["raw"]
        baseline = data["baseline"]
        denominator = data["denominator"]
        mask = data["mask"]
        dff = np.full(raw.shape, np.nan)
        dff[:, mask] = data["predicted_dff"]
        raw_fit = np.broadcast_to(baseline, raw.shape).copy()
        raw_fit[:, mask] += denominator[mask] * dff[:, mask]
        measured_dff = (raw - baseline) / denominator
        dff_limit = np.abs(data["dff_limits"]).max()
        width = (.91 - .105) / nframes - .006
        panel_h = 7.4 * width / 5.6
        fig = plt.figure(figsize=(7.4, 5.6))
        modes = [
            (raw, raw_fit, "gray", Normalize(*data["raw_limits"]), "Intensity (a.u.)", "A  H8 fluorescence"),
            (measured_dff, dff, "RdBu_r", TwoSlopeNorm(0, -dff_limit, dff_limit), "ΔF/F", "B  H8 fluorescence change"),
        ]
        for mi, (observed, predicted, cmap, norm, label, title) in enumerate(modes):
            top = .91 - mi * .46
            fig.text(.02, top + .045, title, fontsize=10, fontweight="bold")
            for ri, images in enumerate((observed, predicted)):
                y = top - panel_h - ri * (panel_h + .035)
                for j, (frame, image) in enumerate(zip(frames, images)):
                    ax = fig.add_axes([.105 + j * (width + .006), y, width, panel_h])
                    art = ax.imshow(image, cmap=cmap, norm=norm, interpolation="nearest")
                    ax.set(xticks=[], yticks=[])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    if j == 0:
                        ax.set_ylabel("Original" if ri == 0 else "Product", fontsize=8.5, labelpad=5)
                    if ri == 0:
                        excluded = frame in data["excluded"]
                        ax.set_title(f"{data['seconds'][j]:.0f}s\nf{frame}", fontsize=7.8,
                                     pad=3, color="#b44e43" if excluded else "#222")
                        if excluded:
                            ax.add_patch(Rectangle((-.5, -.5), 256, 256, fill=False, ec="#d46a5b", lw=1.2))
                    if ri == 1 and j == nframes - 1:
                        length = 200 / (float(data["length_um"]) / 255)
                        ax.plot([237 - length, 237], [237, 237], color="white" if mi == 0 else "black", lw=1.1)
            color_ax = fig.add_axes([.914, top - 2 * panel_h - .035, .011, 2 * panel_h + .035])
            colorbar = fig.colorbar(art, cax=color_ax)
            colorbar.ax.tick_params(labelsize=7.5, pad=2)
            colorbar.set_label(label, fontsize=8.5, labelpad=2)
    return fig

def apply_print_style(path, index):
    """Apply manuscript-width text sizes to the vector elements before raster export."""
    root = ET.parse(path).getroot()
    _, _, width_pt, height_pt = map(float, root.get("viewBox").split())
    if index <= 4 or index == 8:
        width_pt += 8 if index <= 4 else 10
        root.set("viewBox", f"0 0 {width_pt} {height_pt}")
        root.set("width", f"{width_pt}pt")
    printed_width = 5.9 if index <= 4 else 6.45
    size = 8 * width_pt / (72 * printed_width)
    time_index = 0
    for element in root.iter(f"{{{SVG}}}text"):
        style = element.get("style", "")
        if not re.search(r"font-size: [\d.]+px", style):
            continue
        text = element.text or ""
        target_size = size
        if index <= 4 and re.fullmatch(r"\d+\.\d s", text):
            element.text = None
            letter = ET.SubElement(element, f"{{{SVG}}}tspan", {"font-weight": "700"})
            letter.text = chr(ord("a") + time_index)
            letter.tail = "  " + text
            time_index += 1
        if index == 5 and text in {"AE_2", "H_3"}:
            element.text = text.replace("_", "")
        if index == 5 and text == "Traditional PINN (2019)":
            element.text = LABELS[1]
        if index == 8:
            if text.startswith(("A  ", "B  ")):
                element.text = text[0].lower() + text[1:]
                element.set("y", str(float(element.get("y")) - 3.5))
                element.attrib.pop("transform", None)
            elif text in ("Intensity (a.u.)", "ΔF/F"):
                x, y = float(element.get("x")) + 8, float(element.get("y"))
                element.set("x", str(x))
                element.set("transform", f"rotate(-90 {x} {y})")
            elif re.fullmatch(r"\d+s", text):
                element.text = text[:-1] + " s"
            elif re.fullmatch(r"f\d+", text):
                target_size = max(8.2, size * .92)
        element.set("style", re.sub(r"font-size: [\d.]+px", f"font-size: {target_size:.3f}px", style))
    if index == 5:
        for x, y, label in ((32.456, 10.763, "a"), (302.608, 10.763, "b"),
                            (32.456, 216.967, "c"), (302.608, 216.967, "d")):
            node = ET.SubElement(root, f"{{{SVG}}}text", {
                "x": str(x), "y": str(y), "style": f"font-family: 'Arial'; font-size: {size:.3f}px; font-weight: 700",
            })
            node.text = label
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return printed_width, width_pt


def render(figure_id, output_dir):
    index = int(figure_id[1:])
    stem = output_dir / FILES[figure_id]
    with plt.rc_context({"font.family": "Arial", "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        if index <= 4:
            fig = error_maps(index)
        else:
            fig = {5: long_gaps, 6: fusion_control, 7: activation, 8: motion}[index]()
        try:
            if index == 7:
                for ext in (".png", ".pdf", ".svg"):
                    fig.savefig(stem.with_suffix(ext), dpi=450)
                return
            svg = stem.with_suffix(".svg")
            if index in (5, 6):
                # The constrained-layout solver feeds the previous draw into the next.
                # Reproduce the two preliminary export passes from the manuscript.
                from io import BytesIO
                for ext in ("png", "pdf"):
                    fig.savefig(BytesIO(), format=ext, dpi=240)
            fig.savefig(svg, dpi=300 if index == 8 else 240)
            width, width_pt = apply_print_style(svg, index)
            target_width = round(width * 400)
            subprocess.run(["node", str(HERE / "supp_render.cjs"), str(svg), str(stem.with_suffix(".png")),
                            str(target_width), str(width_pt)], check=True)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", choices=list(FILES), nargs="+", default=list(FILES))
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for figure_id in args.figures:
        render(figure_id, args.output_dir)
