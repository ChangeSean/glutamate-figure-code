"""Verify the three frozen S11 rows using standard-library Python."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NAMES = {"product": "Product compleX-PINN", "traditional": "PINN", "spinn": "SPINN"}


def checked(item, name):
    path = ROOT / item[name]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != item[name + "_sha256"]:
        raise ValueError(f"Reference checksum mismatch: {path}")
    return json.loads(raw)


def main():
    index = json.loads((ROOT / "reference/index.json").read_text(encoding="utf-8"))
    expected_parameters = {
        "product": 256 * 16 + 1,
        "traditional": (3+1)*128 + 2*(128+1)*128 + 128+1,
        "spinn": 3*(3*(1+1)*64 + 3*(64+1)*64 + (64+1)*64),
    }
    print("Method | Neural parameters | Final L2 (%) | End-to-end (s) | Time to 8% (s)")
    assert {r["method"] for r in index["timing"]} == set(NAMES)
    for item in index["timing"]:
        timing = checked(item, "timing")
        history = checked(item, "history")
        method = item["method"]
        assert (timing["method"], timing["repeat"], timing["backend"]) == (method, "warm", "new")
        assert timing["steps"] == 8000 and timing["stream_sha256"] == index["stream_sha256"]
        assert [rec["step"] for rec in history] == list(range(250, 8001, 250))
        assert expected_parameters[method] == item["neural_parameters"]
        final = history[-1]["whole_held_relative_L2_percent"]
        assert math.isclose(final, timing["metrics"]["whole_held"]["relative_L2_percent"], abs_tol=1e-5)
        setup = timing["stages_seconds"]["data_setup_including_sampling"]
        hit = next((s for s in history if s["whole_held_relative_L2_percent"] <= 8), None)
        archived = timing["targets"]["8"]
        target = "NR"
        if hit is None:
            assert archived is None
        else:
            seconds = setup + hit["train_s"] + hit["prediction_calibration_seconds"]
            assert hit["step"] == archived["step"]
            assert math.isclose(seconds, archived["setup_train_and_readout_seconds"], abs_tol=1e-7)
            target = f"{seconds:.2f}"
        print(f"{NAMES[method]} | {expected_parameters[method]} | {final:.2f} | {timing['pipeline_seconds']:.2f} | {target}")


if __name__ == "__main__":
    main()
