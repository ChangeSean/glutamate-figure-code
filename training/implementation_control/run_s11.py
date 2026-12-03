"""Train one S11 method on AE2 using the archived minibatch and timing protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
DEFAULT_DATA = TRAINING / "05_data/prepared/D010"
TRAIN_SHA = "7fe447ed3b357e760e1d757e3b0d3bb58143d6cc220eaf3eb7cea044d6631ab0"
HELD_SHA = "498461e449bfd8b5ed2856a2715b280356df590eed9cde2e12893a621ec728bf"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("product", "traditional", "spinn"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA,
                        help="AE2 central-gap directory with train.npz, dataset.json and held.npz")
    parser.add_argument("--output-dir", required=True, type=Path, help="destination for this reproduction")
    parser.add_argument("--smoke", action="store_true",
                        help="run 250 updates to exercise the checkpoint and readout; default is 8000")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    meta = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    if meta["movie"] != "local_AE_2" or meta["condition"] != "gap30_mid" or meta["observation_count"] != 12:
        parser.error("The matched S11 benchmark uses AE2, twelve fitting frames and the central 30% gap.")
    if meta["train_sha256"] != TRAIN_SHA or digest(dataset / "train.npz") != TRAIN_SHA:
        parser.error("The AE2 training file differs from the frozen input.")
    if meta["held_sha256"] != HELD_SHA or not (dataset / "held.npz").is_file():
        parser.error("Evaluation requires the frozen held.npz alongside the training inputs.")
    sys.path.insert(0, str(TRAINING / "recipes/shared"))
    import torch
    if sys.platform != "win32" or not torch.cuda.is_available():
        parser.error("The matched implementation uses Windows with NVIDIA CUDA-enabled PyTorch.")
    output = args.output_dir.resolve()
    folder = output / args.method / "new/warm"
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"A result directory already exists at {folder}; choose a new --output-dir.")
    steps = 250 if args.smoke else 8000
    if args.method == "traditional":
        from pinn import case
        case(dataset, output, steps)
    else:
        from product_spinn import case
        case(args.method, dataset, output, steps)
    # Check the reference-file bytes only after fitting and measuring the timed pipeline.
    if digest(dataset / "held.npz") != HELD_SHA:
        raise ValueError("The evaluation file differs from the frozen held data.")
    if not args.smoke:
        expected = json.loads((HERE / "reference/index.json").read_text())["stream_sha256"]
        actual = json.loads((folder / "timing.json").read_text())["stream_sha256"]
        if actual != expected:
            raise ValueError("The minibatch stream differs from that used for S11.")


if __name__ == "__main__":
    main()
