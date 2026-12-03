"""Redraw the three supplementary figures from deposited values and image arrays."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.setdefault("SOURCE_DATE_EPOCH", "1796256000")

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from lxml import etree as ET
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "supplementary"
FILES = {
    "S1": "S1_implementation_control",
    "S2": "S2_activation_confirmation",
    "S3": "S3_H8_motion",
}
SVG = "http://www.w3.org/2000/svg"
PRINT_WIDTH_PT = 6.45 * 72


def fusion_control():
    data = json.loads((DATA / "fusion_time.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    ax.bar([0, 1], [data["native_complete_training_s"], data["fused_cold_training_s"]],
           color=["#98bfc1", "#00858b"])
    ax.set(title="Separate implementation control: AE2, 12 observations", ylabel="Training time (s)",
           xticks=[0, 1], xticklabels=["Native closed derivatives\n+ CUDA Graph", "Fused closed derivatives\n+ CUDA Graph"])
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


def tag(local):
    return f"{{{SVG}}}{local}"

def props(node):
    return dict(pair.strip().split(": ", 1) for pair in node.get("style", "").strip(";").split(";") if pair.strip())

def put_style(node, attrs):
    node.set("style", "; ".join(f"{k}: {v}" for k, v in attrs.items()))

def embed_delta(node):
    # Windows Symbol uses a symbol-code cmap. Preserve its actual glyph outline in SVG
    # and keep the Latin F/F typeset in editable Arial text.
    symbol = TTFont(findfont(FontProperties(family="Symbol"), fallback_to_default=False))
    arial = TTFont(findfont(FontProperties(family="Arial"), fallback_to_default=False))
    symbol_cmap = symbol["cmap"].getcmap(3, 0)
    delta_name = (symbol_cmap.cmap[0xF044] if symbol_cmap is not None
                  else symbol.getBestCmap()[ord("Δ")])
    delta = symbol.getGlyphSet()[delta_name]
    pen = SVGPathPen(symbol.getGlyphSet())
    delta.draw(pen)
    font_size = float(props(node)["font-size"][:-2])
    font_scale = font_size / symbol["head"].unitsPerEm
    delta_width = delta.width * font_scale
    latin_width = sum(arial["hmtx"][arial.getBestCmap()[ord(c)]][0] for c in "F/F") * font_size / arial["head"].unitsPerEm
    center_x, y = float(node.get("x")), float(node.get("y"))
    left = center_x - (delta_width + latin_width)/2
    group = ET.Element(tag("g"), transform=node.get("transform", ""), role="img")
    group.set("aria-label", "ΔF/F")
    ET.SubElement(group, tag("title")).text = "ΔF/F"
    glyph = ET.SubElement(group, tag("path"), d=pen.getCommands(), transform=f"translate({left:.7f} {y:.7f}) scale({font_scale:.9f} {-font_scale:.9f})")
    glyph.set("data-character", "Δ")
    glyph.set("data-font-family", "Symbol")
    glyph.set("data-font-glyph", delta_name)
    attrs = props(node)
    attrs["text-anchor"] = "start"
    latin = ET.SubElement(group, tag("text"), x=f"{left+delta_width:.7f}", y=str(y))
    put_style(latin, attrs)
    latin.text = "F/F"
    node.getparent().replace(node, group)
    symbol.close()
    arial.close()


def style_svg(svg, is_motion):
    root = ET.parse(str(svg), ET.XMLParser(no_network=True, resolve_entities=False)).getroot()
    _, _, width, height = map(float, root.get("viewBox").split())
    if is_motion:
        # Allow room for the two vertical colour-bar labels.
        width += 10
        root.set("viewBox", f"0 0 {width} {height}")

    unit_pt = PRINT_WIDTH_PT / width
    root.set("width", f"{PRINT_WIDTH_PT:.8f}pt")
    root.set("height", f"{height * unit_pt:.8f}pt")
    for node in root.iter():
        if "stroke:" not in node.get("style", ""):
            continue
        style = props(node)
        if style.get("stroke") in (None, "none"):
            continue
        if is_motion and style.get("stroke") == "#d46a5b":
            # The red frame straddles the image boundary; show both halves.
            node.attrib.pop("clip-path", None)
        width_units = float(style.get("stroke-width", 1))
        style["stroke-width"] = str(max(1 / unit_pt, width_units) + 0.00000001)
        put_style(node, style)

    for node in list(root.iter(tag("text"))):
        text = node.text or ""
        style = props(node)
        style["font-size"] = f"{8 / unit_pt:.8f}px"
        if is_motion:
            if text.startswith(("A  H8", "B  H8")):
                node.text = text[0].lower() + text[1:]
                node.set("y", str(float(node.get("y")) - 3.5))
                node.attrib.pop("transform", None)
                style["font-weight"] = "700"
            elif text in ("Intensity (a.u.)", "ΔF/F"):
                x, y = float(node.get("x")) + 8, float(node.get("y"))
                node.set("x", str(x))
                node.set("transform", f"rotate(-90 {x} {y})")
            elif re.fullmatch(r"\d+s", text):
                node.text = text[:-1] + " s"
        put_style(node, style)
        if node.text == "ΔF/F":
            embed_delta(node)
    svg.write_bytes(ET.tostring(root, xml_declaration=True, encoding="UTF-8"))


def render(figure_id, output):
    stem = output / FILES[figure_id]
    if figure_id == "S2":
        subprocess.run([sys.executable, str(HERE / "plot_activation.py"), str(stem.with_suffix(".png"))], check=True)
        return

    is_motion = figure_id == "S3"
    with plt.rc_context({"font.family": "Arial", "font.size": 9, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "svg.hashsalt": "glutamate-supplementary"}):
        fig = motion() if is_motion else fusion_control()
        try:
            if not is_motion:
                # Match the constrained-layout pass sequence of the submitted bar chart.
                for ext in ("png", "pdf"):
                    fig.savefig(BytesIO(), format=ext, dpi=240)
            svg = stem.with_suffix(".svg")
            fig.savefig(svg, dpi=300 if is_motion else 240)
            style_svg(svg, is_motion)
            subprocess.run(["node", str(HERE / "supp_render.cjs"), str(svg),
                            str(stem.with_suffix(".png")), "2580", str(PRINT_WIDTH_PT)], check=True)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", choices=FILES, nargs="+", default=list(FILES))
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for figure_id in args.figures:
        render(figure_id, args.output_dir)
