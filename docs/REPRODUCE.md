# Reproducing V18 multi-phase abdominal MRI segmentation

## 1. Prepare the environment

Use Linux, Bash, Python 3.11, a BF16-capable NVIDIA GPU and a CUDA toolkit compatible with PyTorch. DeepSpeed CPU Adam and FlashAttention need a working compiler toolchain. A previously working Sa2VA + MedSAM3 environment can be reused via `V18_MEDSAM3_PYTHON`. The following is a suggested clean installation, not a lockfile from the training server. Choose the torch build for your host. The example uses CUDA 12.4.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel ninja packaging 'setuptools>=68,<81'
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.3 --no-build-isolation
python -m pip check
git clone https://github.com/Joey-S-Liu/MedSAM3.git external/MedSAM3
git -C external/MedSAM3 checkout --detach 84f43118b5b67b50abad81d7c946681ebb97dcda
```

Run all commands at the repository root. The launcher adds the pinned MedSAM3 checkout directly to the import path. It must include `lora_layers.py`, `sam3/model_builder.py` and the BPE vocabulary in `sam3/assets/`. Use an isolated environment. The research scripts enable offline Hugging Face loading and rely on trusted model code and files. No launcher downloads data or weights.

## 2. Supply the pretrained assets

Obtain these from their authors under their respective terms.

| Environment variable | Asset |
|---|---|
| `SA2VA_LINGSHU_PATH` | Full [Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B) snapshot with tokenizer, processor, configuration and weights |
| `MEDSAM3_SAM3_CKPT` | [SAM3](https://huggingface.co/facebook/sam3) file `sam3.pt`, reference revision `3c879f39826c281e95690f02c7821c4de09afae7` |
| `MEDSAM3_AUTHOR_LORA_CKPT` | [MedSAM3 v1](https://huggingface.co/lal-Joey/MedSAM3_v1) file `best_lora_weights.pt` |

The training preflight checks SAM3 and the author LoRA by SHA-256. The task-specific V18 checkpoint stores trainable tensors only, so all three original inputs are needed for both training and evaluation.

## 3. Configure private files

Keep data and logs outside the public repository. With the following layout you only need to export `RJ_FLL_SHARED_ROOT`. Paths are illustrative.

```text
<private-root>/
  pretrained/lingshu/Lingshu-7B/
  compare/medsam/sam3.pt
  compare/medsam/best_lora_weights.pt
  dce_v1_manifest.tsv
  data/
    RJ_FLL_Sa2VA_annotations/
      slice_annotations.jsonl
      label_ontology.json
    RJ_FLL_mpMRI/<study_id>/lap.nii.gz
    RJ_FLL_mpMRI/<study_id>/<phase>.nii.gz
    mask/<patient_id>/lap_mask.nii.gz
```

```bash
export RJ_FLL_SHARED_ROOT=/path/to/private-root
export V18_RETRAIN_OUTPUT_ROOT="$RJ_FLL_SHARED_ROOT/work_dirs"
export V18_RETRAIN_RUNTIME="$RJ_FLL_SHARED_ROOT/runtime"
export MEDSAM3_SOURCE_DIR="$PWD/external/MedSAM3"
```

The optional overrides `RJ_FLL_ANNOTATIONS_DIR`, `RJ_FLL_IMAGE_ROOT`, `RJ_FLL_MASK_ROOT` and `RJ_FLL_DCE_MANIFEST` point directly to the corresponding directories or TSV. Use absolute paths. Reuse the original manifest from the authorized environment if it was previously installed alongside the private V18 configs. The public source contains no study list.

- **Manifest** is a UTF-8 TSV with a `study_id` column. It selects included studies.
- **Slice annotations** are UTF-8 JSON lines. Each record identifies a slice by `sample_id`, `patient_id`, `study_id`, `phase`, and zero-based `z_index`. Each entry in `targets` contains an integer `label_value` present on that slice. The reader keeps targets in the [task vocabulary](../v18_at1/labels.py) before sampling. Only slices with eligible targets enter the training and validation pools.
- **Ontology** maps string label IDs under `labels` to `canonical_en` and optional `canonical_zh` and `prompt_bank` fields. English prompt categories start with `en_`.
- **Geometry** uses LAP as the reference. Provide usable NIfTI affine and spatial units, integer masks and matching anatomy. The loader samples available auxiliary volumes on the LAP plane. The phase order is `lap, preartery, pv, delay, adc, dwi(b0), dwi(b1), ip, op, t2`. See [reader](../projects/sa2va/datasets/rj_fll_v16.py) and [protocol](../projects/sa2va/v16_protocol.py).

These synthetic snippets illustrate the structure of one annotation and its ontology entry. They do not meet the cohort-size checks.

```json
{"sample_id":"demo_z3","patient_id":"demo_subject","study_id":"demo_study","phase":"lap","z_index":3,"targets":[{"label_value":4}]}
```

```json
{"labels":{"4":{"canonical_en":"gallbladder","prompt_bank":{"en_direct":["Segment the gallbladder."]}}}}
```

## 4. Reproduce the training protocol

```bash
bash run.sh preflight
bash run.sh smoke
bash run.sh train
```

The preflight checks the original study population even for training smoke tests. The reference cohort has 41,054 natural training slices before eligibility checks. Training uses 70,000 samples including replay. Validation samples 512 eligible slices deterministically. Actual target counts are measured during preflight and verified during training. Patient split ratios are 0.8/0.1/0.1 with seed 20260928. Five requests are drawn per slice with lesion sampling weight 5.0. Repeated requests marked -1 do not contribute to Dice.

| Training parameter | Value |
|---|---|
| Initialization | Original pretrained assets, iteration 0 |
| Schedule | 100,000 iterations, 5,000 warmup to 4e-5, cosine decay to 1e-6 |
| Optimizer | CPU Adam, weight decay 0.05, betas 0.9 and 0.999 |
| Execution | One GPU, BF16, ZeRO-2 CPU optimizer offload, batch 1, accumulation 4 |
| Mask losses | Focal weight 200, Dice weight 15 |
| Validation | Every 5,000 iterations on 512 slices. Checkpoint ranking and standalone evaluation both use the [AT1 inference configuration](../README.md). |

The train command starts a new directory every time. It writes `v18_retrain_summary.csv`, a best-checkpoint receipt `v18_retrain_best.json` and only three checkpoint files. The organ rank prioritizes runs with lesion Dice at least 0.8100. The other two rank by balanced and lesion Dice respectively. No pre-existing V18 checkpoint is a training input.

- `best_rjfll_organ_macro_dice.pth`
- `best_rjfll_balanced_dice.pth`
- `best_rjfll_lesion_macro_dice.pth`

## 5. Select a checkpoint and evaluate

Use a checkpoint from the current training run or supply a compatible 95k V18 organ or balanced checkpoint explicitly. When no path is given, the evaluator looks for exactly one AT1 organ checkpoint with a matching training receipt in `V18_RETRAIN_OUTPUT_ROOT`.

```bash
export CKPT=/path/to/run/best_rjfll_organ_macro_dice.pth
bash run.sh eval-smoke --checkpoint "$CKPT"
bash run.sh eval --checkpoint "$CKPT"
```

Both modes check all trainable tensor names and shapes. Full validation verifies the target fingerprint when the input is a checkpoint trained with this label map. The [reference table](../results/validation.csv) summarizes archived per-class scores. The reader samples eligible targets before model inference, so a fresh run can have different requests and class means.

Each invocation creates a unique run directory with `console.log` and `EXIT_STATUS.txt`. Evaluation writes `at1.json`, `summary.csv` and `per_label.csv` with scores and counts for that run. Keep the full run directory private.

## 6. Reuse the inference policy

For an initialized V18 model and the validation dataset, the following returns masks for one slice.

```python
from projects.sa2va.datasets.rj_fll_v16 import v16_collect_fn
from v18_at1 import predict_at1

batches = [v16_collect_fn([item]) for item in dataset.prepare_views(index)]
masks = predict_at1(model.eval(), batches)
```

Use one caller per model. The research reader expects annotated targets. To adapt to a different cohort, supply a compatible reader, define its label mapping and establish separate split, count and evaluation checks. For reuse with independent probability maps, see the standalone [fusion example](../README.md). It takes no ground-truth masks. Its native input is a **prediction**.
