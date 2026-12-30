# Harmonia-RFD3

[RFdiffusion3](https://doi.org/10.1126/science.aeh2982) with fold conditioning: a secondary-structure string and a block adjacency map tell the
model which elements a protein has and which of them touch. This folder holds the inference code only.

[← Back to the main page](../README.md) · [Weights](https://huggingface.co/AI-PD/Harmonia) · [Draw inputs in ProteinPilot](https://ai-pd-lab.github.io/ProteinPilot/)

## Setup

Linux, Python 3.12 and an NVIDIA GPU. From the repository root:

```bash
python3.12 -m venv .venv-rfd3 && source .venv-rfd3/bin/activate
pip install -e "./rfd3/foundry[rfd3]" huggingface_hub
python checkpoints/download.py --model rfd3
```

## Check the install

Without arguments the launcher writes three small example inputs and designs four proteins for each:

```bash
bash rfd3/scripts/inference/normal_ss_adj_inference/run_normal_ss_adj_inference.sh
```

Designs are written to `harmonia_rfd3_out/designs/`.

## Run a ProteinPilot drawing

1. Choose **RFD3** in the top bar and click **Download → Download all (.zip)**.
2. Unzip, open `<name>_rfd3.sh` and set the paths at the top:

   | Variable | Set it to |
   |---|---|
   | `HARMONIA` | your clone of this repository |
   | `PYTHON` | `<clone>/.venv-rfd3/bin/python` |
   | `SCAFFOLD_DIR` | the unzipped folder |
   | `OUT_DIR` | where the designs should go |

   The weights are found at `$HARMONIA/checkpoints/Harmonia-RFD3.ckpt`. You can also fill these in once under **Flags → Environment**.
3. `bash <name>_rfd3.sh`

## Run your own tensors

```json
{
  "my_fold": {
    "length": "150",
    "ss_file": "/path/my_fold_ss.pt",
    "adj_file": "/path/my_fold_adj.pt"
  }
}
```

```bash
INPUT_JSON=/path/my_inputs.json OUT_ROOT=/path/out \
    bash rfd3/scripts/inference/normal_ss_adj_inference/run_normal_ss_adj_inference.sh
```

| Tensor | Shape | Values |
|---|---|---|
| `ss` | `[L]` | `0` helix, `1` strand, `2` loop, `3` masked |
| `adj` | `[L, L]` | `1` contact, `0` explicit non-contact, `2` masked |

> [!IMPORTANT]
> Fill pairs you have no opinion about with `2`, not `0`. A `0` says the two elements must **not** touch, and a map full of zeros pulls folds apart.

| Launcher variable | Default | Meaning |
|---|---|---|
| `N_BATCHES`, `DIFFUSION_BATCH_SIZE` | 1, 4 | designs per input = product of the two |
| `NUM_TIMESTEPS` | 120 | sampling steps |
| `CFG_SCALE` | 2.0 | guidance strength on the fold conditioning (`USE_CFG=False` turns it off) |
| `CKPT` | `checkpoints/Harmonia-RFD3.ckpt` | weights |

## More

- [Input format in detail](docs/ss_adj_inference.md): motifs, ligands, scaffold expansion
- [`ss_ratio`](docs/ss_ratio_conditioning.md): one number that sets the overall sheet fraction instead of a full topology

License: PolyForm Noncommercial 1.0.0 for the Harmonia parts, BSD 3-Clause for the foundry-derived code ([`NOTICE.md`](../NOTICE.md)).
