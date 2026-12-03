# Training and frozen configurations

Each fit reconstructs one recording or one analytical diffusion field. The training input contains the permitted observation times and sampled fluorescence values. The planar diffusion prior uses a fixed diffusivity of 116 µm²/s. The publication fits use 8,000 joint updates, an initial learning rate of 0.02 with cosine decay, a constant PDE weight of 0.0001, 4,096 observation samples and 2,048 residual samples per step.

## Run a fit

Use Windows, Python 3.12 and an NVIDIA CUDA GPU. The reference machine used an RTX 4060 (8 GB) and PyTorch 2.3.1 with CUDA 11.8. The fused operator loads the CUDA driver and the NVRTC library bundled with this PyTorch build. To keep the training environment separate from the plotting dependencies, run the following from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv-training
.\.venv-training\Scripts\python -m pip install -r training/requirements.txt
.\.venv-training\Scripts\python training/reproduce.py verify
.\.venv-training\Scripts\python training/reproduce.py list --method product --kind real --condition gap30_mid
.\.venv-training\Scripts\python training/reproduce.py inspect --record R0196
.\.venv-training\Scripts\python training/reproduce.py smoke --record R0196
.\.venv-training\Scripts\python training/reproduce.py train --record R0001
```

`verify` checks all released training-source and configuration digests, all 42 observation archives, and the separation of observed and withheld frames. `inspect` lists the observations, architecture size and training schedule for one fit. `smoke` runs four updates to check the GPU implementation. `train` runs the published schedule. To retrain the first AE2 central-gap fit, use `train --record R0196`.

On the reference RTX 4060, a full rerun of the Product fits R0001 and R0196 reproduced every final neural parameter in the archived checkpoints exactly.

| Example record | Condition | Neural parameters |
| --- | --- | ---: |
| R0001 | Product compleX-PINN, analytical diffusion, seed 0 | 4,097 |
| R0002 | PINN, same simulation and seed | 33,665 |
| R0003 | CoPINN, same simulation and seed | 51,072 |
| R0004 | SPINN, same simulation and seed | 51,072 |
| R0005 | CWP-PINN, same simulation and seed | 33,665 |
| R0196 | Product compleX-PINN, AE2 central 30% gap, seed 0 | 4,097 |
| R0286 | Product compleX-PINN, H3 central 30% gap, seed 0 | 4,097 |
| R0661, R0662 | Fixed Cauchy and fixed-scale tanh, analytical diffusion, seed 0 | 1,793 |

Outputs go to `training/outputs/<recipe>/runs/<task-id>/`. They include the initialization, optimization history, sampling audit, resumable state and final checkpoint. Smoke checks use a separate `smoke/` folder. Pass `--output DIR` to choose a different output root and `--resume` to continue an interrupted run in that root. Use one training process at a time on the reference GPU. Training fits the latent field to normalized observations. The paper's final real-image errors additionally use a static, spatially varying gain and offset fitted on the observed frames after training.

## Frozen sources and observations

- [Article protocol](configs/article_protocol.json) specifies the optimization, architectures, seed counts and observation model.
- [Records](configs/records.json) maps 688 IDs to a dataset, seed, model and frozen recipe. The collection contains 660 benchmark fits, 22 fixed-activation fits and six qualitative interruption fits. Eleven existing Product fits also supply the trainable-Cauchy activation reference.
- [Datasets](configs/datasets.json) identifies the prepared observation sets in [05_data/prepared](05_data/prepared). The fluorescence data derive from Bellandi et al., [BioImage Archive S-BIAD464](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD464). Each record uses its own measurement times and spatial scale.
- [Training sources](recipes) contain the original Python and CUDA model and optimizer files. Byte-identical files shared by all recipes are stored once under `shared/`. The launcher loads the recipe-specific modules first. Only the publication's selected methods are exposed by the registry. Historical defaults in the archived source are superseded by the launcher's dataset, output and kernel-cache paths.
- [Source manifest](configs/source_manifest.json) records the SHA-256 of each loaded source, the released configurations, and the original review-archive registries. The repository uses portable dataset and task identifiers in place of filesystem locations from the development machine.
- The [full-step implementation control](implementation_control/) documents the separate Supplementary Table S11 timing experiment. Reproduction of the paper's frozen numerical results and calibration evaluations is also described in the accompanying review archive.

The Product representation builds on the Cauchy activation of [Si et al.](https://doi.org/10.1016/j.jcp.2026.114713). The four numerical comparators follow [PINN](https://doi.org/10.1016/j.jcp.2018.10.045), [CoPINN](https://proceedings.mlr.press/v267/duan25b.html), [SPINN](https://github.com/stnamjef/SPINN), and [CWP-PINN](https://doi.org/10.1016/j.jcp.2026.114773). The frozen files and protocol identify the implementations and widths used here.
