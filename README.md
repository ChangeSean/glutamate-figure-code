# Figures for physics-informed reconstruction of wound-induced glutamate dynamics

This repository redraws the five main figures and eight supplementary figures for *Physics-informed reconstruction of wound-induced glutamate dynamics from interrupted fluorescence imaging in Arabidopsis*. It includes the plotting code and the numerical inputs for the artwork. A CPU is sufficient. The scripts read the measured intensities, frozen reconstruction outputs and simulation results supplied in `data/`.

## Reproduce the figures

Use Python 3.12 in a virtual environment. Install the Python dependencies from the repository root and draw the five main figures with

```shell
python -m pip install -r requirements.txt
python render_figures.py main
```

To include the supplement, install Node.js 20.9 or later and run

```shell
npm ci --prefix scripts
python render_figures.py all
```

To select individual figures and an output directory, run

```shell
python render_figures.py 2 4 S3 --output-dir output
```

The default output directory is `figures/`. Main figures export as PNG, PDF and SVG. Supplementary figures export as PNG and SVG, with an additional PDF for S7. Install Arial to reproduce the manuscript typography. The reference rendering used Windows, Python 3.12, Matplotlib 3.10.8 and Arial. The supplementary PNGs for S1–S6 and S8 use Sharp 0.35.5 to rasterize the final SVG.

## Figures and inputs

| Figure | What the scripts draw | Inputs in `data/` |
| --- | --- | --- |
| 1 | A measured interruption in movie H4 and the Product compleX-PINN architecture | `fig12_h4.npz` |
| 2 | Recorded H4 intensity, reconstructed fluorescence and time courses around the wound | `fig12_h4.npz`, `fig2_product.npz` |
| 3 | Wound-centred regions, radial maps and time courses from AE2 and H3 | `fig3_ae2.npz`, `fig3_h3.npz` |
| 4 | Analytical and reconstructed diffusion fields, profiles, flux and per-seed errors | `fig4_fields.npz`, `fig4_errors.csv` |
| 5 | Parameter counts, reconstruction error and time to target | `fig5_efficiency.json` |
| S1–S4 | Absolute errors by method and withheld frame for AE2 and H3, with regular sampling or a central gap | `supplementary/local_*.npz` |
| S5 | Reconstruction errors across complete and common hidden intervals | `supplementary/long_gaps.json` |
| S6 | Training time for native and fused evaluations of the diffusion operator | `supplementary/fusion_time.json` |
| S7 | Activation shapes and held-frame reconstruction errors | `supplementary/activation.json` |
| S8 | H8 imaging and reconstruction through transient defocus | `supplementary/H8_motion.npz` |

## Data attribution

Annalisa Bellandi and Christine Faulkner deposited the original Arabidopsis iGluSnFR recordings in the BioImage Archive under accession S-BIAD464. The archive lists the dataset under CC0. The microscopy inputs here are selected frames, crops and derived fluorescence measurements from those recordings. The study's frozen fits supply the model reconstructions, numerical comparisons and timings. [BioImage Archive study](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD464) · [Dataset licence record](https://uk1s3.embassy.ebi.ac.uk/bia-integrator-data/pages/S-BIAD464.html) · [Bellandi et al., Science Advances (2022)](https://doi.org/10.1126/sciadv.abo6693)
