"""Redraw the figures for the Arabidopsis glutamate reconstruction study."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MAIN = tuple(str(i) for i in range(1, 6))
SUPPLEMENT = tuple(f"S{i}" for i in range(1, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figures", nargs="*", metavar="FIG",
        help="1–5, S1–S3, main, supplement, or all (default)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "figures",
        help="destination for rendered files (default: figures/ in this repository)",
    )
    args = parser.parse_args()
    groups = {"MAIN": MAIN, "SUPPLEMENT": SUPPLEMENT, "ALL": MAIN + SUPPLEMENT}
    selected = set()
    for value in args.figures or ["all"]:
        figure = value.upper()
        if figure in groups:
            selected.update(groups[figure])
        elif figure in MAIN or figure in SUPPLEMENT:
            selected.add(figure)
        else:
            parser.error(f"unrecognized figure {value!r}. Choose 1–5, S1–S3, main, supplement or all.")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for figure in MAIN:
        if figure in selected:
            print(f"Figure {figure}", flush=True)
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / f"fig{figure}.py"), "--output-dir", str(out)],
                check=True,
            )
    supplement = [figure for figure in SUPPLEMENT if figure in selected]
    if supplement:
        print("Supplementary figures " + ", ".join(supplement), flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "supplementary.py"),
             "--figures", *supplement, "--output-dir", str(out)],
            check=True,
        )
    print(f"Figures saved in {out}")


if __name__ == "__main__":
    main()
