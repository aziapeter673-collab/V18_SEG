# V18 AT1 · Multi-phase abdominal MRI segmentation

[中文说明](docs/README.zh-CN.md) · [Reproduction guide](docs/REPRODUCE.md) · [Per-label results](results/at1_per_label.csv)

V18 segments 10 organs and five lesion classes from text prompts and multi-sequence MRI. Lingshu-7B encodes the prompt and MRI context. Hierarchical SparseLA fusion produces a target-conditioned residual on the late arterial phase (LAP) reference. MedSAM3 decodes the requested masks.

## AT1 reference metrics

These macro averages summarize the [archived AT1 per-label validation scores](results/at1_per_label.csv) for the **95,000-iteration checkpoint**. They cover the ten organ and five lesion classes defined in [labels.py](v18_at1/labels.py).

| Organ macro Dice | Lesion macro Dice | Balanced Dice |
|---:|---:|---:|
| **0.900994** | **0.820619** | **0.860806** |

The internal validation set was used for model selection. Each label contributes its mean 2D target Dice to the group average. Balanced Dice weights both groups equally. For a fresh measurement, use the scores and target counts in `at1.json`. See [aggregate results](results/validation.csv) and the [metric](projects/sa2va/evaluation/rj_fll_v16_metric.py).

## Training configuration

| Setting | Value |
|---|---|
| Initialization | Lingshu-7B, SAM3 and MedSAM3 v1 LoRA |
| Schedule | 100,000 iterations with validation every 5,000 iterations |
| Learning rate | 5,000 warmup iterations to `4e-5`, then cosine decay to `1e-6` |
| Optimizer | DeepSpeed CPU Adam, weight decay 0.05, betas (0.9, 0.999) |
| Batch | One GPU, BF16, ZeRO-2, one slice per microbatch, four accumulation steps |
| Sampling | Five target requests per slice, lesion sampling weight 5.0 |
| MedSAM3 mask loss weights | Focal 200, Dice 15 |

## Inference

V18 applies the same center zoom to the available sequences and maps predictions back to the LAP grid. For each organ, it normalizes the weights over views that cover each pixel.

| Target | 1.00× | 1.08× | 1.16× |
|---|---:|---:|---:|
| Gallbladder and right adrenal gland | 0.20 | 0.30 | 0.50 |
| Other eight organs | 0.50 | 0.25 | 0.25 |
| Five lesion classes | Native mask | — | — |

Candidate score thresholds are 0.50, 0.30 and 0.20 in that order. The decoder stops at the first nonempty mask. Box NMS uses an IoU threshold of 0.50. The output is a 256 × 256 mask with foreground probability strictly above 0.50.

## Try fusion on CPU

Python 3.11 and PyTorch suffice for the standalone fusion API and five offline checks. The checks use synthetic tensors and the published aggregate scores.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
```

The example uses three synthetic probability maps already restored to the same LAP grid. The second target is a lesion and retains its native mask.

```python
import torch
from v18_at1 import fuse_at1

ids = [4, 16]
native = torch.zeros(2, 256, 256, dtype=torch.bool)
native[1, 96:160, 96:160] = True
views = [(torch.full((2, 16, 16), p), torch.ones(16, 16, dtype=torch.bool))
         for p in (0.1, 0.4, 0.9)]
result = fuse_at1(views, native, ids)
assert result[0].all() and torch.equal(result[1], native[1])
```

## Reproduce the research run

The full pipeline requires the private cohort, annotations, manifest, external pretrained assets, and a BF16 CUDA environment. These assets and trained checkpoints are excluded. The cohort-specific checks deliberately enforce the original population. See [setup and data contract](docs/REPRODUCE.md) before running.

| Command | Operation | Weights written |
|---|---|---|
| `bash run.sh check` | Offline CPU checks | None retained |
| `bash run.sh preflight` | Check the training protocol, weights and data | None |
| `bash run.sh smoke` | 8 training iterations and 8 validation slices | None |
| `bash run.sh train` | Train for 100,000 iterations | Three best files per run |
| `bash run.sh eval-smoke --checkpoint "$CKPT"` | 8 slices, 24 forwards | None |
| `bash run.sh eval --checkpoint "$CKPT"` | Evaluate AT1 on 512 slices | None |

Training validation, checkpoint selection and standalone evaluation all use AT1. Each invocation writes to a unique folder. Read **at1.json** for the validation scores.

## Source guide

- [Inference API](v18_at1/__init__.py) and [evaluation](tools/at1/evaluate.py)
- [Training recipe](projects/sa2va/configs/sa2va_lingshu_7b_v18_retrain_100k.py) and [selection rules](projects/sa2va/v18_retrain_plan.py)
- [V18 architecture](projects/sa2va/models/sa2va_v18_medsam3.py), [sequence fusion](projects/sa2va/models/v17_sparsela_fusion.py) and [target residual](projects/sa2va/models/v18_target_residual.py)
- [Multi-view preparation](projects/sa2va/datasets/rj_fll_v18_retrain.py) and [candidate decoding](projects/sa2va/v18_retrain_masks.py)

## Use and attribution

Research use only. This is a prompted 2D segmentation experiment with selected targets. It has not been validated for clinical decisions or autonomous lesion screening. Please keep individual scans, manifests and logs private.

Source code follows [Apache-2.0](LICENSE), preserving upstream notices. See [third-party components](THIRD_PARTY.md) for attribution and separate asset terms.
