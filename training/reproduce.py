"""Reproduce a selected frozen article fit from observations only."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs"
METHODS = ("product", "traditional", "copinn", "spinn", "cwp")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def load_config():
    manifest = read(CONFIG / "source_manifest.json")
    for name, expected in manifest["local_config_sha256"].items():
        checked(CONFIG / name, expected)
    return manifest, read(CONFIG / "records.json"), read(CONFIG / "datasets.json")


def verify_sources(entries):
    for item in entries.values():
        checked(ROOT / item["path"], item["sha256"])


def verify_data(item):
    import numpy as np

    folder = ROOT / item["path"]
    checked(folder / "dataset.json", item["metadata_sha256"])
    checked(folder / "train.npz", item["train_sha256"])
    metadata = read(folder / "dataset.json")
    with np.load(folder / "train.npz", allow_pickle=False) as observations:
        frames = observations["frames"]
        if frames.tolist() != metadata["observation_frames"]:
            raise ValueError(f"Observation frame mismatch for {folder.name}")
        if np.intersect1d(frames, metadata.get("held_frames", [])).size:
            raise ValueError(f"Observed/withheld frame overlap for {folder.name}")
        if np.intersect1d(frames, metadata.get("excluded_motion_frames", [])).size:
            raise ValueError(f"Excluded motion frames in observations for {folder.name}")
        if metadata["train_sha256"] != item["train_sha256"]:
            raise ValueError(f"Observation digest mismatch for {folder.name}")
    return folder


def load_trainer(row):
    recipe = ROOT / "recipes" / row["recipe"]
    sys.path[:0] = [str(recipe), str(ROOT / "recipes/shared")]
    import physical_recovery_train as trainer
    if row.get("variant"):
        from run_glutamate_current_activation_ablation import configure
        trainer, _ = configure(row["variant"])
    return trainer


@contextmanager
def training_lock(output):
    import msvcrt
    with (output / ".training.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            raise RuntimeError(f"Another job is using {output}") from err
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def fit(row, dataset, entries, output, smoke, resume):
    if os.name != "nt":
        raise RuntimeError("The archived CUDA Graph and NVRTC training implementation requires Windows.")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an NVIDIA CUDA GPU and the included PyTorch CUDA build.")

    verify_sources(entries)
    folder = verify_data(dataset)
    trainer = load_trainer(row)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with training_lock(output):
        work = output / row["recipe"]
        result = work / ("smoke" if smoke else "runs") / row["id"]
        if result.exists() and not resume:
            raise FileExistsError(f"{result} already exists. Use --resume or choose a new output directory.")
        work.mkdir(parents=True, exist_ok=True)
        trainer.ROOT = work
        # Force a fresh run even if a machine happens to contain the original development folders.
        trainer.reuse = lambda *args, **kwargs: None
        write(work / "protocol.json", read(CONFIG / "article_protocol.json"))
        write(work / "source_hashes.json", {k:v["sha256"] for k,v in entries.items()})
        task = {k:v for k,v in row.items() if k not in
                {"uid","role","recipe","parameters","dataset","activation_reference"}}
        task["dataset"] = str(folder)
        record = trainer.fit(task, smoke=smoke)
        expected = 4 if smoke else 8000
        if record["step"] != expected or record["neural_parameters"] != row["parameters"]:
            raise RuntimeError("The completed step count or parameter count disagrees with the frozen record.")
        if record.get("held_labels_opened_in_fit") is not False:
            raise RuntimeError("Missing observation-only training audit.")
        checked(result / "final.pt", record["checkpoint_sha256"])
        print(f"{row['uid']}: {record['step']} steps, {record['neural_parameters']} parameters. {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="list released article records")
    ls.add_argument("--method", choices=METHODS)
    ls.add_argument("--kind", choices=["simulation","real"])
    ls.add_argument("--condition")
    ls.add_argument("--movie")
    sub.add_parser("verify", help="check the frozen sources, configurations, data hashes and observation splits")
    sub.add_parser("inspect", help="show the chosen record and model metadata").add_argument("--record", required=True)
    for name, description in [("smoke","four training steps for an implementation check"),
                              ("train","the full frozen article training run")]:
        p = sub.add_parser(name, help=description)
        p.add_argument("--record", required=True)
        p.add_argument("--output", type=Path, default=ROOT / "outputs")
        p.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest, records, datasets = load_config()
    if args.command == "list":
        for row in records:
            if all(not value or row[k] == value for k,value in vars(args).items() if k != "command"):
                print(row["uid"], row["recipe"], row["movie"], row["condition"], row["method"],
                      row["seed"], row.get("variant",""), sep="\t")
        return
    if args.command == "verify":
        for entries in manifest["recipes"].values():
            verify_sources(entries)
        for item in datasets.values():
            verify_data(item)
        print(f"Verified {len(records)} record definitions, {len(manifest['recipes'])} recipes, "
              f"and {len(datasets)} prepared observation sets.")
        return
    try:
        row = next(r for r in records if r["uid"] == args.record)
    except StopIteration:
        parser.error(f"Unknown record {args.record!r}. Use list to select a record.")
    dataset = datasets[row["dataset"]]
    entries = manifest["recipes"][row["recipe"]]
    if args.command == "inspect":
        verify_sources(entries)
        folder = verify_data(dataset)
        print(json.dumps({"record":row,"input":dataset,
                          "observed_frames":read(folder/"dataset.json")["observation_frames"],
                          "protocol":read(CONFIG/"article_protocol.json")[row["kind"]]}, indent=2))
        return
    fit(row, dataset, entries, args.output, args.command=="smoke", args.resume)


if __name__ == "__main__":
    main()
