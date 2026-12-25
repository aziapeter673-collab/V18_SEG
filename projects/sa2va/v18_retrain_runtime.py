"""Record AT1 Dice and keep only the three best model-weight files."""

import csv
import json
import math
import os
from pathlib import Path
import tempfile

from mmengine.dist import get_world_size, is_main_process
import torch

from .v16_protocol import ACTIVE_LABELS
from .v18_medsam3_runtime import V18MedSAM3AuditHook
from .v18_retrain_plan import (BEST_FILENAMES, BEST_NAME, DICE_KEYS, LESION_FLOOR, PEAK_LR, SCALES,
                              SUMMARY_NAME, checkpoint_rank, validation_steps)
from .v18_retrain_val import AT1Metric, unwrap_v18


def atomic_write(path, writer):
    handle = tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp",
                                         dir=path.parent, delete=False)
    staged = Path(handle.name)
    try:
        with handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path, data):
    content = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda handle: handle.write(content))


class V18RetrainAuditHook(V18MedSAM3AuditHook):
    def __init__(self, smoke=False):
        super().__init__(smoke=smoke)
        self.validations = []
        self.best = {}
        self.fingerprint = None

    def before_train(self, runner):
        if get_world_size() != 1 or runner.iter != 0:
            raise RuntimeError("V18 retrain uses a fresh optimizer and the original single-GPU protocol.")
        self.root = Path(runner.work_dir)
        new_files = (*BEST_FILENAMES.values(), SUMMARY_NAME, BEST_NAME)
        for name in new_files:
            path = self.root / name
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Expected a new V18 retrain work directory: {path}")
        super().before_train(runner)
        rates = [group.get("initial_lr", group["lr"]) for group in runner.optim_wrapper.optimizer.param_groups]
        if not rates or any(not math.isclose(rate, PEAK_LR, rel_tol=1e-8) for rate in rates):
            raise ValueError(f"Expected the original V18 peak LR {PEAK_LR}, found {rates}.")
        print(f"V18_RETRAIN_INITIALIZATION=ORIGINAL_PRETRAINED; START_ITER=0; PEAK_LR={PEAK_LR}", flush=True)

    def after_val_epoch(self, runner, metrics=None):
        if not is_main_process():
            return
        iteration = int(runner.iter)
        scheduled = validation_steps(self.smoke)
        if len(self.validations) == len(scheduled) or iteration != scheduled[len(self.validations)]:
            raise RuntimeError(f"Unexpected V18 retrain validation at iteration {iteration}.")
        scores = {k.removeprefix("rjfll/"): float(v) for k,v in metrics.items() if k.startswith("rjfll/")}
        samples = 8 if self.smoke else 512
        if scores["samples"] != samples or runner.val_loop.forward_calls != samples * len(SCALES):
            raise RuntimeError("Unexpected AT1 validation size")
        if not self.smoke:
            report = json.loads((self.root / "preflight.json").read_text(encoding="utf8"))
            counts = {int(k.split("/")[1][:2]): int(v) for k,v in scores.items() if k.startswith("count/")}
            expected = {int(k): int(v) for k,v in report["val_target_counts"].items()}
            if counts != expected or set(counts) != ACTIVE_LABELS or scores["targets"] != sum(counts.values()):
                raise ValueError("AT1 population differs from preflight")
        if any(not math.isfinite(scores[k]) for k in DICE_KEYS):
            raise FloatingPointError("Non-finite AT1 Dice")
        (metric,) = [entry for entry in runner.val_loop.evaluator.metrics if isinstance(entry, AT1Metric)]
        current = metric.last_fingerprint
        if current is None or (self.fingerprint is not None and self.fingerprint != current):
            raise RuntimeError("Validation requests or ground truth changed between checkpoints.")
        self.fingerprint = current

        row = dict(iteration=iteration, samples=int(scores["samples"]), targets=int(scores["targets"]),
                   labels_evaluated=int(scores["labels_evaluated"]), forwards=runner.val_loop.forward_calls,
                   lesion_qualified=scores["lesion_macro_dice"] >= LESION_FLOOR,
                   ground_truth_sha256=current)
        for key in DICE_KEYS:
            row[key] = scores[key]
        per_label = {int(key.rsplit("/", 1)[1][:2]): value for key, value in scores.items() if key.startswith("dice/")}
        row.update({f"at1_dice_{i:02d}": per_label.get(i) for i in sorted(ACTIVE_LABELS)})
        with (self.root / SUMMARY_NAME).open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not handle.tell():
                writer.writeheader()
            writer.writerow(row)
        self.validations.append(iteration)
        print("V18_RETRAIN_VALIDATION=" + json.dumps(row, allow_nan=False), flush=True)
        if not self.smoke:
            self.update_best(runner, row)

    def update_best(self, runner, row):
        improved = [name for name in BEST_FILENAMES
                    if name not in self.best or checkpoint_rank(name, row) > checkpoint_rank(name, self.best[name])]
        if not improved:
            return
        # ZeRO-2 keeps the weights used for validation on this GPU. Only copy
        # trainable tensors; frozen tensors come from the original initializers.
        model = unwrap_v18(runner.model)
        state = {name: parameter.detach().to(device="cpu", copy=True)
                 for name, parameter in model.named_parameters() if parameter.requires_grad}
        if not state or any(parameter.numel() == 0 for parameter in state.values()):
            raise RuntimeError("Expected nonempty replicated V18 trainable parameters.")
        for name in improved:
            path = self.root / BEST_FILENAMES[name]
            metadata = dict(kind=name, filename=path.name, iteration=row["iteration"],
                            **{k: row[k] for k in DICE_KEYS}, lesion_floor=LESION_FLOOR,
                            lesion_qualified=row["lesion_qualified"],
                            ground_truth_sha256=row["ground_truth_sha256"], policy="AT1", label_ids=sorted(ACTIVE_LABELS),
                            tensors=len(state))
            payload = {"state_dict": state, "meta": metadata}
            atomic_write(path, lambda handle: torch.save(payload, handle))
            self.best[name] = metadata
            write_json(self.root / BEST_NAME, self.best)
            print(f"V18_RETRAIN_BEST={name}; ITER={row['iteration']}; "
                  f"LESION_QUALIFIED={int(row['lesion_qualified'])}; PATH={path}", flush=True)

    def after_train(self, runner):
        super().after_train(runner)
        if tuple(self.validations) != validation_steps(self.smoke):
            raise RuntimeError("The V18 retrain validation schedule did not complete.")
        if not self.smoke and self.best.keys() != BEST_FILENAMES.keys():
            raise RuntimeError("Expected the best Balanced, organ and lesion model weights.")
