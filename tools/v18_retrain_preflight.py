"""Verify the original initialization, 100k schedule and fixed MRI validation split."""

import json
import os
from pathlib import Path
import sys

from mmengine.config import Config

import hashlib
import copy
import tempfile
import numpy as np
from xtuner.registry import BUILDER
from projects.sa2va.v16_protocol import ACTIVE_LABELS
from projects.sa2va.models.medsam3_seg_backend import verify_author_lora
from projects.sa2va.datasets.rj_fll_v16 import RJFLLV16Dataset, v16_collect_fn
from projects.sa2va.datasets.rj_fll_v18_retrain import RJFLLRetrainValDataset, retrain_val_collect_fn
from projects.sa2va.models.medsam3_seg_backend import MedSAM3SegBackend
from projects.sa2va.models.sa2va_v18_retrain import Sa2VAV18Retrain
from projects.sa2va.v16_protocol import LESION_IDS, PHASES
from projects.sa2va.v18_retrain_plan import MASK_DICE_WEIGHT, MIN_LR, PEAK_LR, TRAIN_ITERS, VALIDATION_INTERVAL, WARMUP_ITERS
from projects.sa2va.v18_retrain_runtime import V18RetrainAuditHook
from projects.sa2va.v18_retrain_val import AT1Metric, V18RetrainValLoop


def verify_weights(backend):
    weights = Path(backend.checkpoint)
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e":
        raise ValueError(f"Expected the original official SAM3 sam3.pt used in the MedSAM3 comparison: {weights}")
    verify_author_lora(backend.author_lora)


def target_counts(dataset):
    counts = {}
    for index in range(dataset.real_len()):
        record = dataset._read_record(index)
        rng = np.random.default_rng(dataset._stable_seed(
            f"{dataset.split_seed}|{record['sample_id']}|dce_primary_sample"))
        labels = {int(target["label_value"]) for target, group in dataset._select_targets(record, rng=rng)
                  if not group}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
    return counts


def check_population(cfg, receipt):
    train = BUILDER.build(copy.deepcopy(cfg.train_dataloader.dataset.datasets[0]))
    val = BUILDER.build(copy.deepcopy(cfg.val_dataloader.dataset))
    replay = train.balance_report["replay_samples_by_label"]
    if train.full_natural_sample_count + train.skipped_empty_slices != 41054 or train.real_len() != 70000:
        raise ValueError("Unexpected V16 training population or replay budget.")
    if set(replay) != set(LESION_IDS) or not all(replay.values()):
        raise ValueError(f"Unexpected V16 replay allocation: {replay}")
    counts = target_counts(val)
    if val.real_len() != 512 or set(counts) != ACTIVE_LABELS or val.full_replay_sample_count:
        raise ValueError(f"Unexpected validation targets: {counts}")

    indices = [0, 1, 2]
    for label in LESION_IDS:
        indices.append(int(np.flatnonzero(train.forced_target_labels == label)[0]))
    inspected = [train.prepare_data(i) for i in (indices[0], indices[3], indices[-1])]
    coverage = {}
    for item in inspected:
        names = item["aux_phase_names"]
        valid = item["v16_patch_valid"]
        if names[0] != "lap" or set(names) - set(PHASES) or not bool(valid[0].all()):
            raise ValueError(f"Invalid V16 reference plane or phase list: {names}")
        if any(label not in ACTIVE_LABELS and label != -1 for label in item["target_label_ids"].tolist()):
            raise ValueError("Unsupported label in V16 example.")
        for name, mask in zip(names, valid):
            coverage[name] = max(coverage.get(name, 0.0), float(mask.float().mean()))
    if not any(fraction > 0 for name, fraction in coverage.items() if name != "lap"):
        raise ValueError("No valid auxiliary-sequence patches in the preflight examples.")

    report = dict(status="PASS", train_length=train.real_len(), train_natural=train.full_natural_sample_count,
                  replay_samples_by_label=replay, val_length=val.real_len(), val_target_counts=counts,
                  smoke_indices=indices, sample_patch_coverage=coverage)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=receipt.parent, delete=False) as stream:
        json.dump(report, stream, indent=2)
    Path(stream.name).replace(receipt)
    print(f"V16_DATA=PASS; VAL_SLICES={val.real_len()}; VAL_TARGETS={sum(counts.values())}; "
          f"LABELS={len(counts)}; REPLAY={replay}", flush=True)
    print("V16_LAP_PATCH_COVERAGE=" + json.dumps(coverage), flush=True)


def main():
    cfg = Config.fromfile(sys.argv[1])
    ds = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    model = cfg.model
    if (model.type is not Sa2VAV18Retrain or model.grounding_encoder.type is not MedSAM3SegBackend
            or model.pretrained_pth is not None or model.pretrained_non_mllm_pth is not None
            or cfg.load_from is not None or cfg.resume or model.mask_dice_weight != MASK_DICE_WEIGHT):
        raise ValueError("V18 retrain must use Dice 15 and start from the original pretrained initialization.")

    linear, cosine = cfg.param_scheduler
    optim = cfg.optim_wrapper.optimizer
    if (cfg.train_cfg.max_iters != TRAIN_ITERS or cfg.train_cfg.val_interval != VALIDATION_INTERVAL
            or cfg.train_cfg.val_begin != VALIDATION_INTERVAL or optim.lr != PEAK_LR
            or optim.weight_decay != 0.05 or tuple(optim.betas) != (0.9, 0.999)
            or linear.begin != 0 or linear.end != WARMUP_ITERS or linear.start_factor != 1e-5
            or cosine.begin != WARMUP_ITERS or cosine.end != TRAIN_ITERS
            or cosine.T_max != TRAIN_ITERS - WARMUP_ITERS or cosine.eta_min != MIN_LR
            or cfg.train_dataloader.batch_size != 1 or cfg.val_dataloader.batch_size != 1
            or ds["gradient_accumulation_steps"] != 4 or ds["train_micro_batch_size_per_gpu"] != 1
            or ds["zero_optimization"]["stage"] != 2
            or ds["zero_optimization"]["offload_optimizer"]["device"] != "cpu" or not ds["bf16"]["enabled"]):
        raise ValueError("Unexpected change to the original 100k optimizer, schedule or ZeRO-2 setup.")

    (train,) = cfg.train_dataloader.dataset.datasets
    val = cfg.val_dataloader.dataset
    if (train.type is not RJFLLV16Dataset or train.split != "train" or not train.balance_lesions
            or train.target_epoch_samples != 70000 or val.type is not RJFLLRetrainValDataset or val.split != "val"
            or val.balance_lesions or val.max_samples != 512 or not val.deterministic_sampling
            or cfg.train_dataloader.collate_fn.type is not v16_collect_fn
            or cfg.val_dataloader.collate_fn.type is not retrain_val_collect_fn
            or cfg.val_cfg.type is not V18RetrainValLoop or cfg.default_hooks.checkpoint is not None):
        raise ValueError("Expected AT1 validation and best-only checkpointing.")
    for dataset in (train, val):
        if (tuple(dataset.phases) != PHASES or tuple(dataset.balance_labels) != LESION_IDS
                or dataset.split_seed != 20260928 or dataset.num_classes_per_sample != 5
                or dataset.lesion_sampling_weight != 5.0 or dataset.include_union_targets
                or dataset.semantic_side != 280):
            raise ValueError("Unexpected V18 MRI image or label settings.")
    (metric,) = cfg.val_evaluator
    (hook,) = cfg.custom_hooks
    if (metric.type is not AT1Metric or metric.threshold != 0 or not metric.require_all_labels
            or hook.type is not V18RetrainAuditHook or hook.smoke):
        raise ValueError("Expected AT1 validation with best-only checkpoints.")
    verify_weights(model.grounding_encoder)
    check_population(cfg, Path(os.environ["RJ_FLL_AUX_PREFLIGHT_FILE"]))
    print("V18_RETRAIN_PREFLIGHT=PASS; INITIALIZATION=ORIGINAL_PRETRAINED; TRAIN_ITERS=100000; "
          "FROZEN_SOURCE_WEIGHTS=READ_ONLY; MASK_DICE_WEIGHT=15; VAL_SLICES=512; POLICY=AT1",
          flush=True)


if __name__ == "__main__":
    main()
