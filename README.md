# Physics-informed reconstruction of glutamate reporter signals across imaging gaps in wounded *Arabidopsis* leaves

This repository contains the Product compleX-PINN model, the frozen training recipes for the manuscript comparisons, and the code and inputs for five main figures and three supplementary figures.

## Train the models

The [training guide](training/README.md) lists the model sources, record identifiers and instructions for fitting an individual recording or the analytical simulation. Each record selects its method, observation split, seed and training configuration. The archived CUDA training implementation targets Windows with an NVIDIA GPU. Use the bundled observation files to repeat a fit. The supplementary timing experiment has its own [implementation and instructions](training/implementation_control/README.md).

## Reproduce the figures

Drawing the figures uses a CPU and the included measurements and reconstruction outputs. The publication artwork was rendered on Windows with Python 3.12 and the Arial and Symbol fonts. Install the Python packages from the repository root, then run the main figures:

```shell
python -m pip install -r requirements.txt
python render_figures.py main
```

For all eight figures, install Node.js 20.9 or later and the locked JavaScript dependencies, then run:

```shell
npm ci --prefix scripts
python render_figures.py all
```

Use `supplement` for S1–S3 or select figures individually, for example `python render_figures.py 2 4 S3 --output-dir output`. By default, files are written to `figures/`. Every figure is exported as PNG and SVG. Figures 1–5 and S2 also have a vector PDF.

| Figure | Content |
| --- | --- |
| 1 | The interruption in recording H4 and the Product compleX-PINN architecture |
| 2 | Wound-centred fluorescence in H4 across the interruption |
| 3 | Regional fluorescence curves and radial maps for recordings AE2 and H3 |
| 4 | Analytical diffusion fields and flux, field and derivative errors, and the comparison with linear interpolation and PCHIP inside the gap |
| 5 | Model size, accuracy, run times and time to the target error |
| S1 | Mean training time across three matched seeds for the native and fused diffusion operators |
| S2 | Held-frame errors for three activation settings in simulation, AE2 and H3 |
| S3 | Measured and reconstructed H8 fluorescence across transient defocus |

S1 is drawn from the recorded training times, S2 from the individual seed records, and S3 from the H8 source and reconstructed image arrays. Figure 4 uses the same twelve observations and the same gap evaluation points for the interpolation and Product comparisons.

## Data attribution

Annalisa Bellandi and Christine Faulkner deposited the original *Arabidopsis* iGluSnFR recordings in the BioImage Archive under accession S-BIAD464. The archive lists the dataset under CC0. The microscopy inputs here are selected frames, crops and derived fluorescence measurements from those recordings. [BioImage Archive study](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD464) · [Dataset licence record](https://uk1s3.embassy.ebi.ac.uk/bia-integrator-data/pages/S-BIAD464.html) · [Bellandi et al., Science Advances (2022)](https://doi.org/10.1126/sciadv.abo6693)
