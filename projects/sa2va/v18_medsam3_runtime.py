"""Check that the eight-step run trains the target residual and all three SparseLA-m branches."""

import json
import math
from pathlib import Path

import torch
from mmengine.hooks import Hook

from .v16_protocol import ACTIVE_LABELS, LESION_IDS
from .zero2_accumulation_guard_v13_medsam3 import ensure_optimizer_accumulation


def _trained_value(parameter):
    if hasattr(parameter, "_hp_mapping"):
        from deepspeed.utils import safe_get_full_fp32_param

        value = safe_get_full_fp32_param(parameter)
        if value is not None:
            return value.detach().float().cpu().clone()
    return parameter.detach().float().cpu().clone()


class V18MedSAM3AuditHook(Hook):
    priority = "LOWEST"

    def __init__(self, smoke=False):
        self.smoke = smoke

    def before_train(self, runner):
        wrapper = runner.optim_wrapper
        optimizers = (getattr(wrapper, "optimizer", None),
                      getattr(getattr(wrapper, "model", None), "optimizer", None),
                      getattr(getattr(runner.model, "model", None), "optimizer", None),
                      getattr(runner.model, "optimizer", None))
        for optimizer in optimizers:
            if hasattr(optimizer, "async_accumulate_grad_in_cpu_via_gpu"):
                ensure_optimizer_accumulation(optimizer)
                break
        if not self.smoke:
            return
        model = runner.model
        while getattr(model, "module", model) is not model:
            model = model.module
        fusion = model.sparsela_fusion
        mask_lora = next(parameter for name, parameter in model.grounding_encoder.named_parameters()
                         if name.startswith("native.segmentation_head.") and name.endswith(".lora_B")
                         and parameter.requires_grad)
        self.parameters = {
            "seg_projection": model.text_hidden_fcs[-2].weight,
            "medsam3_mask_lora": mask_lora,
            "t1_value": fusion.t1.value.weight,
            "t2_value": fusion.t2.value.weight,
            "between_groups_value": fusion.between.value.weight,
            "target_output": model.target_residual.output.weight,
            "target_condition": model.target_residual.prompt.weight,
        }
        self.starts = {name: _trained_value(value) for name, value in self.parameters.items()}
        self.gradient_seen = {}
        self.handles = [parameter.register_hook(self._track_gradient(name))
                        for name, parameter in self.parameters.items()]
        self.targets = dict.fromkeys(LESION_IDS, 0)

    def _track_gradient(self, name):
        def observe(grad):
            peak = grad.detach().abs().amax()
            event = torch.isfinite(peak) & (peak > 0)
            self.gradient_seen[name] = (event if name not in self.gradient_seen
                                       else self.gradient_seen[name] | event)
        return observe

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.smoke:
            for ids in data_batch["data"]["target_label_ids"]:
                for label in ids.tolist():
                    if label not in ACTIVE_LABELS and label != -1:
                        raise ValueError(f"Unsupported V18 target label: {label}")
                    if label in self.targets:
                        self.targets[label] += 1
        for key, value in (outputs or {}).items():
            if "loss" in key and not math.isfinite(float(value)):
                raise FloatingPointError(f"Nonfinite loss at iteration {runner.iter + 1}: {key}={value}")

    def after_train(self, runner):
        audit = dict(iterations=int(runner.iter), smoke=self.smoke,
                     peak_gib=torch.cuda.max_memory_allocated() / 1024**3)
        if self.smoke:
            for handle in self.handles:
                handle.remove()
            audit["target_counts"] = self.targets
            audit["updated"] = {}
            audit["nonzero_gradient"] = {name: bool(self.gradient_seen.get(name, False))
                                         for name in self.parameters}
            for name, parameter in self.parameters.items():
                current = _trained_value(parameter)
                audit["updated"][name] = bool(torch.isfinite(current).all() and not torch.equal(current, self.starts[name]))
            if (runner.iter != 8 or not all(self.targets.values()) or not all(audit["updated"].values())
                    or not all(audit["nonzero_gradient"].values())):
                raise RuntimeError(f"V18 smoke update checks failed: {audit}")
        Path(runner.work_dir, "v18_medsam3_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("V18_MEDSAM3_RUN_AUDIT=" + json.dumps(audit), flush=True)
