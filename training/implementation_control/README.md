# Matched full-step training on AE2

This directory reproduces the three implementations reported in Supplementary Table S11. The experiment fits Product compleX-PINN, PINN and SPINN to the same 12 observed frames of recording AE2 with the middle 30% withheld. Each method uses seed 0 and the same 8,000 batches of 4,096 observation samples and 2,048 residual samples. The spatial diffusivity is 116 µm²/s. Adam uses a cosine schedule starting at 0.02, a fixed PDE weight of 0.0001 and gradient clipping at 1. The CUDA Graph captures the complete optimization step. Product uses the fused Cauchy kernel, SPINN uses axis contractions and forward differentiation, and PINN uses the three-layer width-128 tanh model.

## Verify the published rows on a CPU

From the repository root, run:

```shell
python training/implementation_control/verify_s11.py
```

The standard-library command checks the original three warm timing records and their checkpoint histories against SHA-256 digests. It calculates the neural parameters from the model dimensions, verifies the matched sampling hash, and reports final whole-held relative L2, elapsed time, and time to 8% error. The recorded measurements came from an RTX 4060, one warm timing per method.

## Train and score on a GPU

Use the Windows CUDA environment specified in the training README. Run each command in a fresh Python process, sequentially on the same device:

```shell
python training/implementation_control/run_s11.py product --output-dir outputs/s11
python training/implementation_control/run_s11.py traditional --output-dir outputs/s11
python training/implementation_control/run_s11.py spinn --output-dir outputs/s11
```

The default input is `training/05_data/prepared/D010`. The sampler, sparse-frame initialization and loss read only `train.npz`. Each fit saves the final model before opening `held.npz` for scoring. The affine gain and offset use the 12 observed frames only. All 69 held frames enter the whole-held relative L2. Each method produces its final checkpoint, calibrated predictions, timing record, and retrospective checkpoint scores under `<output-dir>/<method>/new/warm/`. Choose a fresh output directory to repeat an existing fit.

Each executable performs the archived warm-up before the timer starts. End-to-end timing begins when loading the prepared data and ends after writing the calibrated predictions. The training phase stores CPU snapshots every 250 updates. After end-to-end timing the program evaluates those snapshots, taking the first at or below 8% and adding its elapsed training time, setup time and one prediction with calibration. NR denotes no qualifying checkpoint. Initialization, warm-up, GPU and disk speed can affect timings between environments.

Add `--smoke` and use a separate output directory to exercise fitting, prediction and scoring in 250 updates. This shortened execution has a different sampling stream and provides an installation check. The full 8,000-step command validates its stream against the original shared SHA-256.

Supplementary Figure S1 is a separate native-versus-fused Product experiment with 12 uniformly spaced observations and three matched seeds. Its bars come from that experiment, while the S11 measurements apply to the central-gap split and compare three methods.

## Source correspondence

The implementation reuses the model and GPU kernels in `training/recipes/shared/`. The complete-step update, matched batches, warm-up, timing boundaries, calibration and checkpoint readout are adapted from the source files named and fingerprinted in `reference/index.json`. The CLI supplies repository-relative inputs and requires a separate output directory. The six timing and scoring JSONs in `reference/` are byte-identical to their original counterparts in the submission archive.
