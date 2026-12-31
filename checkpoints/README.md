# Weights

The Harmonia weights are hosted at [huggingface.co/AI-PD/Harmonia](https://huggingface.co/AI-PD/Harmonia).

```bash
pip install huggingface_hub
python checkpoints/download.py --model all      # or: --model rfd3 | --model rfd4
```

| Weights | Files | Size | Runs with |
|---|---|---|---|
| **Harmonia-RFD3** | `Harmonia-RFD3.ckpt` | 2.7 GB | [`rfd3/`](../rfd3/README.md) |
| **Harmonia-RFD4** | `Harmonia-RFD4/config.json`, `Harmonia-RFD4/model.safetensors` | 1.7 GB | [`rfd4/`](../rfd4/README.md) |
| **Harmonia-RFD4-R4** ([separate download](../rfd4/README.md#setup)) | `Harmonia-RFD4-R4/config.json`, `Harmonia-RFD4-R4/model.safetensors` | 1.7 GB | [`rfd4/`](../rfd4/README.md) |

<details>
<summary>SHA-256 checksums</summary>

```
a8736da389620a45466a3dc57ec2c91dec04ec199ecc3cb07e498860fdf62fba  Harmonia-RFD3.ckpt
183370a2844c9f7842124cde87378ac59dcce71c5f49fe834a78c93d50d2b0cb  Harmonia-RFD4/model.safetensors
8cc7962c4cbf532ba7fafb3c7621bd5300d4fd26be68cf816b220e1bb4fc27a9  Harmonia-RFD4-R4/model.safetensors
```

</details>

License: PolyForm Noncommercial 1.0.0. The base models (RFdiffusion3, RFD4-Proteina) are BSD 3-Clause; see [`NOTICE.md`](../NOTICE.md).
