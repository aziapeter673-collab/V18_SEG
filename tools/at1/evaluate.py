"""Evaluate a V18 checkpoint with AT1."""
import csv
import json
import math
import argparse
import copy
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from mmengine.config import Config
from xtuner.registry import BUILDER
from projects.sa2va.datasets.rj_fll_v16 import v16_collect_fn
from projects.sa2va.datasets.rj_fll_v18_retrain import RJFLLRetrainValDataset
from projects.sa2va.v18_retrain_val import AT1Metric
from projects.sa2va.models.sa2va_v18_retrain import Sa2VAV18Retrain
from projects.sa2va.v18_retrain_masks import predict_sample
from projects.sa2va.v18_retrain_plan import SCALES, NMS_IOU, PIXEL_THRESHOLD, SCORE_THRESHOLDS, DICE_KEYS
from v18_at1.labels import ACTIVE_LABELS, LABELS, LESION_IDS
from weights import resolve, load_weights

SEED = 20260928


def smoke_indices(dataset):
    wanted = {4, 11, *LESION_IDS}
    selected = []
    for i in range(len(dataset)):
        record = dataset._read_record(i)
        seed = dataset._stable_seed(f"{dataset.split_seed}|{record['sample_id']}|dce_primary_sample")
        targets = dataset._select_targets(record, rng=np.random.default_rng(seed))
        present = {int(t["label_value"]) for t, group in targets if not group}
        if present & wanted:
            selected.append(i)
            wanted.difference_update(present)
        if not wanted:
            break
    if wanted:
        raise ValueError(f"Missing smoke labels {wanted}")
    selected.extend(i for i in range(8) if i not in selected)
    return sorted(selected[:8])


def prepare_model(model, device):
    complex_buffers = {n: t.dtype for n,t in model.named_buffers() if t.is_complex()}
    if not complex_buffers:
        raise RuntimeError("Missing complex V18 rotary embedding buffers.")
    model.bfloat16().to(device=device)
    buffers = dict(model.named_buffers())
    for name, dtype in complex_buffers.items():
        if buffers[name].dtype != dtype or buffers[name].device.type != torch.device(device).type:
            raise RuntimeError(f"BF16 cast corrupted rotary embeddings: {name}")
    print("AT1_BF16_ROPE=PASS", flush=True)
    return model.eval()


@torch.no_grad()
def evaluate(model, dataset, collect, full):
    indices = range(len(dataset)) if full else smoke_indices(dataset)
    if len(indices) != (512 if full else 8):
        raise ValueError("Unexpected validation size")
    metric = AT1Metric(threshold=0.0, require_all_labels=full, prefix="rjfll")
    model.eval()
    start = time.monotonic()
    for step, index in enumerate(indices, 1):
        batches = [collect([item]) for item in dataset.prepare_views(index)]
        sample = predict_sample(model, batches, model.grounding_encoder)
        metric.process(batches[0], [sample])
        if step == 1 or step % 16 == 0 or step == len(indices):
            print(f"AT1_VALIDATION={step}/{len(indices)} FORWARDS={step*len(SCALES)} "
                  f"ELAPSED_SEC={time.monotonic()-start:.1f}", flush=True)
    scores = {k.removeprefix("rjfll/"): float(v) for k,v in metric.evaluate(len(indices)).items()}
    if scores["samples"] != len(indices) or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid AT1 metrics")
    return scores, metric.last_fingerprint


def save_reports(root, mode, meta, scores, digest):
    if mode == "val" and "label_ids" in meta and digest != meta.get("ground_truth_sha256"):
        raise ValueError("Validation requests differ from the training run")
    if any(f.suffix in {".pth", ".pt", ".ckpt", ".bin", ".safetensors"} for f in root.rglob("*")):
        raise RuntimeError("Unexpected weight file in validation output")
    rows = []
    for i, (label, family) in LABELS.items():
        name = f"{i:02d}_{label}"
        if "dice/"+name in scores:
            rows.append(dict(label=name, family=family, dice=scores["dice/"+name],
                             targets=int(scores["count/"+name])))
    if mode == "val" and len(rows) != len(ACTIVE_LABELS):
        raise RuntimeError("Incomplete AT1 validation")
    summary = dict(policy="AT1", mode=mode, iteration=meta["iteration"],
                   samples=int(scores["samples"]), targets=int(scores["targets"]),
                   forwards=int(scores["samples"])*len(SCALES), saved_weights=0,
                   **{k: scores[k] for k in DICE_KEYS})
    for file, items in (("summary.csv",[summary]), ("per_label.csv",rows)):
        with (root/file).open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    with (root/"at1.json").open("x", encoding="utf8") as f:
        json.dump(dict(**summary, metrics=scores, ground_truth_sha256=digest), f, indent=2, allow_nan=False)
    print("AT1_RESULT=" + json.dumps(summary), flush=True)


def check_config(cfg):
    val = cfg.val_dataloader.dataset
    if (cfg.model.type is not Sa2VAV18Retrain or cfg.model.mask_dice_weight != 15.0
            or val.type is not RJFLLRetrainValDataset or val.split != "val" or val.split_seed != SEED
            or not val.deterministic_sampling or val.max_samples != 512 or val.include_union_targets
            or val.semantic_side != 280 or val.lesion_sampling_weight != 5.0
            or val.num_classes_per_sample != 5 or val.balance_lesions
            or SCALES != (1., 1.08, 1.16)
            or NMS_IOU != .50 or PIXEL_THRESHOLD != .50 or SCORE_THRESHOLDS != (.50, .30, .20)):
        raise ValueError("Expected the original V18 100k retrain dataset, model and AT1 settings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "val"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use one CUDA GPU with BF16 support.")
    default = Path(os.environ["RJ_FLL_SHARED_ROOT"]) / "work_dirs"
    checkpoint = resolve(os.environ.get("V18_RETRAIN_OUTPUT_ROOT") or default, args.checkpoint)
    print(f"CHECKPOINT={checkpoint}; POLICY=AT1; SAVE_WEIGHTS=NO", flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    cfg = Config.fromfile(str(args.config))
    check_config(cfg)
    spec = copy.deepcopy(cfg.val_dataloader.dataset)
    dataset = BUILDER.build(spec)
    if len(dataset) != 512:
        raise RuntimeError(f"Expected 512 validation slices, got {len(dataset)}.")
    model = prepare_model(BUILDER.build(copy.deepcopy(cfg.model)), "cuda")
    meta = load_weights(model, checkpoint)
    scores, digest = evaluate(model, dataset, v16_collect_fn, args.mode == "val")
    save_reports(args.output_dir, args.mode, meta, scores, digest)


if __name__ == "__main__":
    main()
