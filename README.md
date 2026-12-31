<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo.png" width="220" alt="Protein Pilot logo">
  </picture>
</p>

<h1 align="center">ProteinPilot &amp; Harmonia</h1>

<p align="center"><b>Draw a protein fold. Get a protein that folds that way.</b></p>

<p align="center">
  <a href="https://ai-pd-lab.github.io/ProteinPilot/"><img src="https://img.shields.io/badge/Open_the_app-GitHub_Page-0A84E0?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Open ProteinPilot on its GitHub page"></a>
  <a href="https://huggingface.co/AI-PD/Harmonia"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-Harmonia-FFB000?style=for-the-badge" alt="Harmonia weights on Hugging Face"></a>
  <a href="https://huggingface.co/spaces/AI-PD/ProteinPilot"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Space-ProteinPilot-FFB000?style=for-the-badge" alt="ProteinPilot on Hugging Face Spaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Noncommercial-0B2F66?style=for-the-badge" alt="License: PolyForm Noncommercial 1.0.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#run-harmonia-rfd4">Run RFD4</a> ·
  <a href="#run-harmonia-rfd3">Run RFD3</a> ·
  <a href="#input-format">Input format</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png">
    <img src="assets/hero-light.png" width="100%" alt="A fold drawn in ProteinPilot, its adjacency map, and proteins generated from it with Harmonia-RFD4 and Harmonia-RFD3">
  </picture>
  <br><sub>Real output of the two downloaded run scripts for this drawing. Each protein was picked from 32 designs. It has all ten drawn contacts, plus two that were not drawn.</sub>
</p>

**ProteinPilot** is a 2D canvas (drawing board) for protein folds. Place helices and strands, connect them, mark which ones touch, and download a folder that is ready to be run with RFdiffusion, RFdiffusion3 or RFD4-Proteina. It works in the browser, needs no installation, and uploads nothing.

**Harmonia** is the pair of models that build what you drew: RFdiffusion3 and RFD4-Proteina, fine-tuned to follow a secondary-structure string and a
map of which secondary structure elements are in contact (defined as 1 pair of Cb's across the secondary structure elements are closer than 6 Å).

| | What it is | Where |
|---|---|---|
| **ProteinPilot** | The web app | [Website](https://ai-pd-lab.github.io/ProteinPilot/) · [Hugging Face Space](https://huggingface.co/spaces/AI-PD/ProteinPilot) · [`index.html`](index.html) |
| **Harmonia-RFD4** | [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) with fold conditioning. **Start here.** | [Code and guide](rfd4/README.md) · Weights: [R3](https://huggingface.co/AI-PD/Harmonia/tree/main/Harmonia-RFD4) (benchmarks), [R4](https://huggingface.co/AI-PD/Harmonia/tree/main/Harmonia-RFD4-R4) (design examples) |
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

ProteinPilot writes the same two arrays for both models, so one drawing can be compared across models. RFD4 reads the secondary structure from the `.cif` file.

| Array | Shape | Values |
|---|---|---|
| Secondary structure `ss` | `[L]` | `0` helix · `1` strand · `2` loop · `3` masked |
| Block adjacency `adj` | `[L, L]` | `1` contact · `0` explicit non-contact · `2` masked |

Two elements are in contact when any pair of their Cβ atoms is within 6 Å. *Masked* means "no opinion" and leaves the choice to the model.
Harmonia-RFD4 also accepts `3` (contact with a large interface) and `4` (clearly apart).

> [!IMPORTANT]
> If you write `adj` yourself, fill unspecified pairs with `2`, not `0`. A `0` says the two elements must **not** touch.

## Repository layout

```
index.html       ProteinPilot, the whole app in one file (served at the website above)
rfd4/            Harmonia-RFD4: add-on for an unmodified RFD4-Proteina install
rfd3/            Harmonia-RFD3: inference code, launcher, input format
checkpoints/     download script for the weights
assets/          images on this page
```

## Citation

If you use ProteinPilot or Harmonia, please cite our paper (manuscript in preparation; the reference will be updated on publication):

> Tueting F.\*, Gerstung L.\*, Kükenshöner T., Schlichthaerle T. **Graphical specification of fold topologies for generative protein design with ProteinPilot.** Manuscript in preparation (2026).
> <sub>\* These authors contributed equally.</sub>

```bibtex
@unpublished{tueting2026_proteinpilot,
  title  = {Graphical specification of fold topologies for generative protein design with {ProteinPilot}},
  author = {Tueting, Ferdinand and Gerstung, Lukas and K{\"u}kensh{\"o}ner, Tim and Schlichthaerle, Thomas},
  year   = {2026},
  note   = {Manuscript in preparation. https://github.com/AI-PD-Lab/ProteinPilot}
}
```

Please also cite the model you ran:

```bibtex
@article{butcher2026_rfdiffusion3,
  title   = {Atomic functional site scaffolding in biopolymers with RFdiffusion3},
  author  = {Butcher, Jasper and others},
  journal = {Science},
  volume  = {394},
  number  = {6827},
  pages   = {eaeh2982},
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
[BSD 3-Clause](LICENSE-BSD-3-Clause). Libraries bundled in the app (Mol\*, three.js, JSZip, React, pako): [their own licenses](THIRD_PARTY_LICENSES).
[`NOTICE.md`](NOTICE.md) says which file falls under which license.

<p align="center">
  <br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/aipd-lab-dark.png">
    <img src="assets/aipd-lab.png" width="260" alt="AIPD Lab: AI-guided protein design">
  </picture>
</p>
