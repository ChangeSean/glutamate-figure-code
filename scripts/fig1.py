"""Figure 1. Show the H4 imaging interruption and the Product network."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch, FancyBboxPatch

from symbol_greek import finish_svg, greek, inline_greek, release_symbol, use_symbol

ROOT = Path(__file__).resolve().parents[1]


def render(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    mx, my = 90, 109  # Wound position in the spatially reduced H4 image.
    lo, top, hi, bot = 53, 70, 130, 147
    with np.load(ROOT / "data/fig12_h4.npz") as data:
        full_image = data["frame_27"]
        obs = data["observations"]
        scale = float(data["um_per_pixel"])
        vmin, vmax = data["raw_limits"]
        x, y = data["crop_origin_xy"]
        detail_images = {27: full_image[top:bot, lo:hi]}
        for frame in (33, 38):
            detail_images[frame] = data[f"crop_{frame}"][
                top - y : bot - y, lo - x : hi - x
            ]

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
        }
    )
    symbol_font = use_symbol()
    theta = "_{" + greek("θ") + "}"
    w, h = 7.4, 4.27
    fig = plt.figure(figsize=(6.48, 4.03), facecolor="white")
    main = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h))
    main.axis("off")
    ink = "#1E2D38"
    secondary = "#465660"
    blue = "#285e86"
    teal = "#007879"
    rust = "#a24425"

    def label(x, y, s, fs=8, ha="left", color=ink, weight="normal", **kw):
        return main.text(
            x,
            y,
            s,
            fontsize=fs,
            ha=ha,
            va="center",
            color=color,
            fontweight=weight,
            **kw,
        )

    def line(x, y, x1, y1, **kw):
        return main.plot([x, x1], [y, y1], **kw)

    def arrow(a, b, **kw):
        main.add_patch(
            FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=6, color=blue, lw=1.05, **kw
            )
        )

    def title(x, t, s):
        label(x, 4.08, t, 8 * 6.48 / 6.45, weight="bold")
        label(x + 0.20, 4.08, s, 9, weight="bold")

    def image_ax(x, y, width, idx, detail=False):
        aa = fig.add_axes((x / w, y / h, width / w, width / h))
        a = detail_images[idx] if detail else full_image
        aa.imshow(a, cmap="gray", interpolation="nearest", vmin=vmin, vmax=vmax)
        aa.set_axis_off()
        return aa

    title(0.03, "a", "Interrupted glutamate imaging")
    title(3.78, "b", "Diffusion-constrained reconstruction")
    line(3.62, 0.14, 3.62, 3.85, color="#d8dfe2", lw=1.05)
    label(0.05, 3.74, "H4  ·  iGluSnFR  ·  frame 27", 8.1, color=secondary)
    aa = image_ax(0.05, 1.08, 2.48, 27)
    aa.add_patch(
        Rectangle(
            (lo - 0.5, top - 0.5), hi - lo, bot - top, fill=False, ec="#F1B95B", lw=1.05
        )
    )
    aa.annotate(
        "Wound",
        xy=(mx, my),
        xytext=(12, 23),
        fontsize=8.2,
        ha="left",
        va="center",
        color="white",
        arrowprops=dict(arrowstyle="-|>", lw=1.05, color="white", shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.16", fc="#11151a", alpha=0.78, ec="none"),
    )
    aa.plot(
        [221 - 200 / scale, 221], [230, 230], c="white", lw=2.1, solid_capstyle="butt"
    )
    aa.text(220, 222, "200 µm", ha="right", va="bottom", color="white", fontsize=8)
    for f, y, kind, c in (
        (27, 2.95, "Observed", teal),
        (33, 2.01, "Excluded", rust),
        (38, 1.07, "Observed", teal),
    ):
        a = image_ax(2.70, y, 0.75, f, True)
        a.add_patch(
            Rectangle((-0.5, -0.5), hi - lo, bot - top, fill=False, ec=c, lw=1.4)
        )
        label(2.99, y - 0.083, f"{f}  {kind}", 8, ha="center", color=c)
    label(0.05, 0.83, "Twelve fitting frames", 8.5, weight="bold")
    label(3.44, 0.83, "Frames 31–34 excluded", 8, ha="right", color=rust)

    def time_x(frame):
        return 0.145 + (frame - 20) / 80 * 3.23

    main.add_patch(
        Rectangle(
            (time_x(30.5), 0.48),
            time_x(34.5) - time_x(30.5),
            0.2,
            fc="#f3d5c6",
            ec=rust,
            lw=1.05,
        )
    )
    line(time_x(20), 0.58, time_x(100), 0.58, color="#52636c", lw=1.05)
    for f in obs:
        main.plot(time_x(f), 0.58, "o", ms=3.6, mfc=teal, mec="white", mew=1.05)
    for f in (20, 40, 60, 80, 100):
        label(time_x(f), 0.40, str(f), 8, "center", secondary)
    label(1.76, 0.18, "Source frame", 8, "center", secondary)
    label(3.80, 3.72, "Cauchy product terms", 9.2, weight="bold")
    label(7.34, 3.72, "Sum + bias", 8.1, "right", secondary)
    positions = (4.43, 5.11, 5.79)
    for x, name in zip(positions, (r"$x$", r"$y$", r"$t$")):
        label(x, 3.45, name, 9, "center", blue)
    term_label_x = 3.95
    term_rows = (3.14, 2.62)
    for row, y in enumerate(term_rows):
        label(
            term_label_x,
            y,
            ("Term\n1", "Term\n256")[row],
            8,
            "center",
            secondary,
            linespacing=1.0,
        )
        for col, x in enumerate(positions):
            main.add_patch(
                FancyBboxPatch(
                    (x - 0.22, y - 0.13),
                    0.44,
                    0.26,
                    boxstyle="round,pad=0.02,rounding_size=0.035",
                    lw=1.05,
                    ec="#aac1d2",
                    fc="#f4f8fb",
                )
            )
            u = np.linspace(-1, 1, 80)
            center = [-0.2, 0.17, 0][(col + row) % 3]
            d = [0.30, 0.45, 0.33][(col + row) % 3]
            odd = [0, 0.44, -0.55][(col + row) % 3]
            val = (d * d + odd * (u - center)) / ((u - center) ** 2 + d * d)
            main.plot(
                x + 0.18 * u,
                y - 0.045 + 0.102 * val / np.max(np.abs(val)),
                c=blue,
                lw=1.05,
            )
            if col < 2:
                label(x + 0.36, y, "×", 9, "center", secondary)
        arrow((6.04, y), (6.30, y))
        main.add_patch(Circle((6.45, y), 0.115, ec=blue, fc="white", lw=1.05))
        label(6.45, y, "×", 10, "center", blue)
        label(6.45, y + 0.196, (r"$w_1$", r"$w_{256}$")[row], 8, "center", blue)
        arrow((6.57, y), (6.96, 2.89))
    label(
        term_label_x,
        sum(term_rows) / len(term_rows),
        r"$\vdots$",
        9,
        "center",
        secondary,
    )
    main.add_patch(Circle((7.1, 2.88), 0.14, ec=blue, fc="#eaf3f9", lw=1.05))
    label(7.1, 2.88, f"${greek('Σ')}$", 10, "center", blue)
    label(7.12, 2.60, f"$c{theta}$", 9.3, "center", blue)
    line(3.80, 2.24, 7.33, 2.24, color="#cdd8dd", lw=1.05)
    label(3.80, 2.03, "Closed-form PDE residual", 8.9, weight="bold")
    label(
        3.81,
        1.68,
        rf"$r{theta}=\partial_t c{theta}-D\,(\partial_{{xx}}c{theta}+\partial_{{yy}}c{theta})$",
        10.0,
        color=blue,
    )
    label(
        3.81, 1.39, r"$D=116\;\mathrm{\mu m}^2\,\mathrm{s}^{-1}$", 8.1, color=secondary
    )
    line(3.80, 1.13, 7.33, 1.13, color="#cdd8dd", lw=1.05)
    label(3.80, 0.90, "Fluorescence calibration", 8.9, weight="bold")
    label(
        3.81,
        0.53,
        rf"$\widehat{{{greek('Δ')}F/F}}(x,y,t)=a(x,y)\,c{theta}(x,y,t)+b(x,y)$",
        9.45,
        color=blue,
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"Figure1_plant_imaging.{ext}", dpi=400)
    plt.close(fig)
    finish_svg(output_dir / 'Figure1_plant_imaging.svg')
    release_symbol(symbol_font)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out", type=Path, default=ROOT / "figures")
    render(parser.parse_args().output_dir)
