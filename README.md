<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo.png" width="220" alt="Protein Pilot logo">
  </picture>
</p>

<h1 align="center">ProteinPilot &amp; Harmonia</h1>

<p align="center"><b>Draw a protein fold. Get a protein that folds that way.</b></p>

<p align="center">
  <a href="https://ai-pd-lab.github.io/ProteinPilot/"><img src="https://img.shields.io/badge/Open_the_app-ProteinPilot-0A84E0?style=for-the-badge" alt="Open ProteinPilot"></a>
  <a href="https://huggingface.co/AI-PD/Harmonia"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-Harmonia-FFB000?style=for-the-badge" alt="Harmonia weights on Hugging Face"></a>
  <a href="https://huggingface.co/spaces/AI-PD/ProteinPilot"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Space-ProteinPilot-FFB000?style=for-the-badge" alt="ProteinPilot on Hugging Face Spaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Noncommercial-0B2F66?style=for-the-badge" alt="License: PolyForm Noncommercial 1.0.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#run-harmonia-rfd4">Run RFD4</a> ·
  <a href="#run-harmonia-rfd3">Run RFD3</a> ·
  <a href="#input-format">Input format</a> ·
  <a href="#results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png">
    <img src="assets/hero-light.png" width="100%" alt="A fold drawn in ProteinPilot, its adjacency map, and proteins generated from it with Harmonia-RFD4 and Harmonia-RFD3">
  </picture>
  <br><sub>Real output of the two downloaded run scripts for this drawing. Each protein was picked from 32 designs. It has all ten drawn contacts, plus two that were not drawn.</sub>
</p>

**ProteinPilot** is a drawing board for protein folds. Place helices and strands, connect them, mark which ones touch, and download a folder that is
ready to run. It works in the browser, needs no installation, and uploads nothing.

**Harmonia** is the pair of models that build what you drew: RFdiffusion3 and RFdiffusion4, fine-tuned to follow a secondary-structure string and a
map of which elements are in contact.

| | What it is | Where |
|---|---|---|
| **ProteinPilot** | The web app | [Website](https://ai-pd-lab.github.io/ProteinPilot/) · [Hugging Face Space](https://huggingface.co/spaces/AI-PD/ProteinPilot) · [`index.html`](index.html) |
| **Harmonia-RFD4** | [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) with fold conditioning. **Start here.** | [Code and guide](rfd4/README.md) · [Weights](https://huggingface.co/AI-PD/Harmonia/tree/main/Harmonia-RFD4) |
| **Harmonia-RFD3** | [RFdiffusion3](https://doi.org/10.1126/science.aeh2982) with fold conditioning | [Code and guide](rfd3/README.md) · [Weights](https://huggingface.co/AI-PD/Harmonia/blob/main/Harmonia-RFD3.ckpt) |

## Quick start

1. **Draw.** Open [ProteinPilot](https://ai-pd-lab.github.io/ProteinPilot/), place helices and strands, connect them with loops, and mark contacts with the Adj tool.
2. **Choose a model** in the top bar: RFD4, RFD3 or the original RFdiffusion (RFD1).
3. **Download** with **Download → Download all (.zip)**. You get the inputs and a run script.
4. **Run** the script on a machine with an NVIDIA GPU, as described below.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/app-dark.png">
    <img src="assets/app-light.png" width="90%" alt="The ProteinPilot canvas with a four-stranded, two-helix fold">
  </picture>
</p>

## Run Harmonia-RFD4

**1. Install** RFD4-Proteina, this repository and the weights (1.7 GB):

```bash
git clone https://github.com/RosettaCommons/RFD4-Proteina.git
(cd RFD4-Proteina && make setup)
git clone https://github.com/AI-PD-Lab/ProteinPilot.git
source RFD4-Proteina/.venv/bin/activate
python ProteinPilot/checkpoints/download.py --model rfd4
```

**2. Point the script at them.** Unzip your ProteinPilot download and set the paths at the top of `<name>_rfd4.sh`:

```bash
RFD4_DIR="/path/to/RFD4-Proteina"
HARMONIA_EXT_DIR="/path/to/ProteinPilot/rfd4"
CKPT_DIR="/path/to/ProteinPilot/checkpoints/Harmonia-RFD4"
```

**3. Run it.** Designs are written to `outputs/inference_samples/`.

```bash
bash <name>_rfd4.sh
```

Running without the app, sampling settings and Python use: [`rfd4/README.md`](rfd4/README.md).

## Run Harmonia-RFD3

**1. Install** the code (Python 3.12) and the weights (2.7 GB):

```bash
git clone https://github.com/AI-PD-Lab/ProteinPilot.git && cd ProteinPilot
python3.12 -m venv .venv-rfd3 && source .venv-rfd3/bin/activate
pip install -e "./rfd3/foundry[rfd3]" huggingface_hub
python checkpoints/download.py --model rfd3
```

**2. Point the script at them.** Unzip your ProteinPilot download and set the paths at the top of `<name>_rfd3.sh`:

```bash
HARMONIA="/path/to/ProteinPilot"
PYTHON="/path/to/ProteinPilot/.venv-rfd3/bin/python"
SCAFFOLD_DIR="/path/to/<name>_rfd3"      # the unzipped folder
OUT_DIR="/path/to/outputs"
```

**3. Run it:**

```bash
bash <name>_rfd3.sh
```

Example inputs, your own tensors and all settings: [`rfd3/README.md`](rfd3/README.md).

> [!TIP]
> Enter your paths once under **Flags → Environment** in the app and every script you download has them filled in.

## What you can design

- **Folds from scratch**, with length ranges to generate a series of variants from one drawing
- **Binders**: import a target structure and draw the interface you want
- **Motif scaffolds**: keep part of a structure fixed and design around it
- **Loop contacts**: say what a loop should touch (RFD3 and RFD4)
- **Several chains** in one run

## Input format

Both models read the same two arrays, so one drawing can be compared across models. ProteinPilot writes them for you.

| Array | Shape | Values |
|---|---|---|
| Secondary structure `ss` | `[L]` | `0` helix · `1` strand · `2` loop · `3` masked |
| Block adjacency `adj` | `[L, L]` | `1` contact · `0` explicit non-contact · `2` masked |

Two elements are in contact when any pair of their Cβ atoms is within 6 Å. *Masked* means "no opinion" and leaves the choice to the model.
Harmonia-RFD4 also accepts `3` (contact with a large interface) and `4` (clearly apart).

> [!IMPORTANT]
> If you write `adj` yourself, fill unspecified pairs with `2`, not `0`. A `0` says the two elements must **not** touch.

## Results

Fold conditioning on five natural folds, 240 designs per model:

| | RFD4-Proteina, secondary structure only | **Harmonia-RFD4** |
|---|---:|---:|
| Fold recovery (secondary structure and contacts) | 0.81 | **0.93** |
| Designs matching the native fold (TM-score ≥ 0.5) | 13 % | **49 %** |
| Designs that split into separate pieces | 10.8 % | **0.4 %** |
| Designable (120 designs, 8 ProteinMPNN sequences each, ESMFold2) | **95 %** | 93 % |

On a benchmark of 49 conditions exported from ProteinPilot, Harmonia-RFD4 formed drawn loop contacts far more often than Harmonia-RFD3 (about 79 %
against 28 % mean recovery), and both needed less sampling time per design than RFdiffusion.

**Known limitation.** Harmonia-RFD4 is meant to be used with a drawing. Without any conditioning, 54 % of its designs split into separate pieces
(RFD4-Proteina: 69 %).

## Repository layout

```
index.html       ProteinPilot, the whole app in one file (served at the website above)
rfd4/            Harmonia-RFD4: add-on for an unmodified RFD4-Proteina install
rfd3/            Harmonia-RFD3: inference code, launcher, input format
checkpoints/     download script for the weights
assets/          images on this page
```

## Citation

If you use ProteinPilot or Harmonia, please cite this repository and the model you ran:

```bibtex
@article{butcher2026_rfdiffusion3,
  title   = {Atomic functional site scaffolding in biopolymers with RFdiffusion3},
  author  = {Butcher, Jasper and others},
  journal = {Science},
  year    = {2026},
  doi     = {10.1126/science.aeh2982}
}
@article{corley2026_rfd4,
  title   = {Biomolecular design through latent reasoning with RFD4-Proteina},
  author  = {Corley, Nathaniel and others},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.12.766037}
}
@article{watson2023_rfdiffusion,
  title   = {De novo design of protein structure and function with RFdiffusion},
  author  = {Watson, Joseph L. and others},
  journal = {Nature},
  volume  = {620},
  pages   = {1089--1100},
  year    = {2023},
  doi     = {10.1038/s41586-023-06415-8}
}
```

The structure viewers in ProteinPilot use [Mol\*](https://doi.org/10.1093/nar/gkab314) (Sehnal *et al.*, *Nucleic Acids Res.* 2021).

## License

ProteinPilot, the Harmonia code and the Harmonia weights: [PolyForm Noncommercial 1.0.0](LICENSE). Code derived from RFdiffusion3 / foundry:
[BSD 3-Clause](LICENSE-BSD-3-Clause). Libraries bundled in the app (Mol\*, three.js, JSZip): [their own licenses](THIRD_PARTY_LICENSES).
[`NOTICE.md`](NOTICE.md) says which file falls under which license.

<p align="center"><sub>AIPD Lab</sub></p>
