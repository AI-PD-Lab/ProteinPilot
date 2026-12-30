# Harmonia-RFD4

[RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) with fold conditioning: a secondary-structure string and a block adjacency map tell
the model which elements a protein has and which of them touch. `harmonia_ext/` is a small add-on; it does not change your RFD4-Proteina install.

[← Back to the main page](../README.md) · [Weights](https://huggingface.co/AI-PD/Harmonia) · [Draw inputs in ProteinPilot](https://ai-pd-lab.github.io/ProteinPilot/)

## Setup

Linux, Python 3.12 and an NVIDIA GPU; see the
[RFD4-Proteina requirements](https://github.com/RosettaCommons/RFD4-Proteina#system-requirements).

```bash
git clone https://github.com/RosettaCommons/RFD4-Proteina.git
(cd RFD4-Proteina && make setup)
git clone https://github.com/AI-PD-Lab/ProteinPilot.git
source RFD4-Proteina/.venv/bin/activate
python ProteinPilot/checkpoints/download.py --model rfd4
```

This downloads checkpoint R3, used for the benchmarks in the paper. The design examples (Fig. 1g) use R4. To run R4, download it and set `CKPT_DIR` to
`<ProteinPilot clone>/checkpoints/Harmonia-RFD4-R4`:

```bash
hf download AI-PD/Harmonia --include "Harmonia-RFD4-R4/*" --local-dir ProteinPilot/checkpoints
```

## Run a ProteinPilot drawing

1. Choose **RFD4** in the top bar and click **Download → Download all (.zip)**.
2. Unzip, open `<name>_rfd4.sh` and set the paths at the top:

   | Variable | Set it to |
   |---|---|
   | `RFD4_DIR` | your RFD4-Proteina clone |
   | `HARMONIA_EXT_DIR` | `<ProteinPilot clone>/rfd4` |
   | `CKPT_DIR` | `<ProteinPilot clone>/checkpoints/Harmonia-RFD4` |

   You can also fill these in once under **Flags → Environment**.
3. `bash <name>_rfd4.sh`. Designs are written to `outputs/inference_samples/`.

## Run it from the command line

The input folder holds, for each design, `<name>.cif` (annotated CIF that carries the secondary structure) and `<name>.adj.npy`. ProteinPilot writes
both.

```bash
CLUSTER=local PYTHONPATH=/path/to/ProteinPilot/rfd4 python -m harmonia_ext.rfd4_generate \
    inputs=/path/to/inputs out_dir=/path/to/out \
    hf_ckpt_path=/path/to/ProteinPilot/checkpoints/Harmonia-RFD4 hf_ckpt_revision=null \
    harmonia_w=1.5 num_replicates=100 batch_size=4 \
    recycle_strategy=thinking_medium generation.args.nsteps=60 \
    generation.model.local_latents.simulation_step_params.tsr_k=1.5 '~metrics'
```

| Setting | Recommended | Meaning |
|---|---|---|
| `harmonia_w` | 1.5 | guidance strength on the fold conditioning; 1.0 turns guidance off |
| `num_replicates` | 100 | designs per input |
| `batch_size` | 4 | lower it if the GPU runs out of memory |
| `...local_latents...tsr_k` | 1.5 | latent sampling temperature used for the reported results (RFD4-Proteina default: 4) |

Every other `rfd4-generate` option works unchanged.

## Input format

| Array | Shape | Values |
|---|---|---|
| `<name>.ss.npy` (optional check) | `[L]` | `0` helix, `1` strand, `2` loop, `3` masked |
| `<name>.adj.npy` | `[L, L]` | `0` non-contact, `1` contact, `2` masked, `3` contact with a large interface, `4` clearly apart |

Contact means any Cβ pair within 6 Å. Masked pairs add exactly nothing to the model input.

## Load it in Python

```python
from harmonia_ext.adj_model import register
register()                                   # before loading: adds the adjacency input to the model

from rfproteina.proteina import Proteina
model = Proteina.from_pretrained("checkpoints/Harmonia-RFD4")
```

## Results

Means from the paper (Fig. 2, checkpoint R3), 1,000 designs per model and task:

| | RFdiffusion | Harmonia-RFD3 | **Harmonia-RFD4** |
|---|---:|---:|---:|
| Fold recovery, 10 fold-conditioning tasks | 60.8 % | 61.5 % | **67.3 %** |
| Fold recovery, 10 motif-scaffolding and binding tasks | 53.5 % | 47.4 % | **70.7 %** |
| Loop recovery, 8 native complexes | – | 7.2 % | **52.9 %** |
| Ligand contact recovery, 10 tasks | – | 53.9 % | **85.4 %** |
| Nucleic-acid contact recovery, 10 tasks | – | 46.7 % | **79.0 %** |

Fold recovery is the share of generated residues, in blocks with at least one specified contact, that have the specified secondary structure and whose
block recovers all of its specified contacts. On the fold-conditioning tasks, the differences between the three models are not significant.

**Limitations** (separate test of R3, not in the paper). Without conditioning, 54 % of designs split into separate pieces (RFD4-Proteina: 69 %). On a hard Rossmann-fold test with every
undrawn pair set to non-contact, 12.5 % split with the full input, 25 % with secondary structure only and 7 % with adjacency only.

## Files

| File | What it does |
|---|---|
| `harmonia_ext/rfd4_generate.py` | command-line entry point, a wrapper around `rfd4-generate` |
| `harmonia_ext/adj_model.py` | the model with the adjacency input, and `register()` |
| `harmonia_ext/generate.py` | guidance on secondary structure and adjacency |
| `harmonia_ext/adj_labels.py` | the state codes |

License: PolyForm Noncommercial 1.0.0. RFD4-Proteina is installed separately (BSD 3-Clause). See [`NOTICE.md`](../NOTICE.md).
