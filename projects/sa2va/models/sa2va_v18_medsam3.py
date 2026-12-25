"""Shared SparseLA-m phase fusion with a Lingshu SEG-conditioned visual residual."""

from contextlib import contextmanager
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F

from .sa2va import Sa2VAModel
from .v16_lingshu_grids import capture_phase_grids, lingshu_visual
from .v17_sparsela_fusion import HierarchicalSparseLAFusion
from .v18_target_residual import TargetConditionedResidual


@contextmanager
def add_dendritic_features(encoder, correction):
    """Modify the per-prompt LAP feature after native image indexing."""
    called = False

    def apply(_module, args, kwargs):
        nonlocal called
        source = kwargs["src"]
        if called or source[-1].shape != correction.shape:
            raise ValueError("MedSAM3 encoder input differs from the V18 per-prompt LAP grid.")
        called = True
        return args, dict(kwargs, src=[*source[:-1], source[-1] + correction.to(source[-1].dtype)])

    handle = encoder.register_forward_pre_hook(apply, with_kwargs=True)
    try:
        yield
        if not called:
            raise RuntimeError("MedSAM3 did not consume the V18 feature correction.")
    finally:
        handle.remove()


class Sa2VAV18MedSAM3(Sa2VAModel):
    experiment_name = "V18"
    label_scope = "15_LABELS"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # The base constructor supplies the existing Lingshu/PEFT and SEG setup.
        # MedSAM3 uses its own detection, matching and mask losses.
        del self.loss_mask, self.loss_dice
        self.grounding_encoder.enable_lora()
        print(f"VERSION={self.experiment_name}; BACKEND=MEDSAM3; TARGET_PROMPT=LINGSHU_SEG; "
              f"SHARED_HEAD={self.label_scope}", flush=True)
        vision_dim = lingshu_visual(self.mllm).config.hidden_size
        sam_dim = self.grounding_encoder.hidden_dim
        self.sparsela_fusion = HierarchicalSparseLAFusion(vision_dim, sam_dim)
        # Expose shared fused channels before its residual projection.
        self.sparsela_fusion.mask_features = nn.Identity()
        self.target_residual = TargetConditionedResidual(self.sparsela_fusion.t1.width, sam_dim)
        print("V18_FUSION=SHARED_3_SPARSELA_M; LAP_RESIDUAL=PER_LINGSHU_SEG", flush=True)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Save Lingshu and trained deltas, including the frozen author LoRA parameters."""
        state = OrderedDict() if destination is None else destination
        for name, parameter in self.named_parameters():
            author_adapter = (name.startswith("grounding_encoder.native.")
                              and name.endswith((".lora_A", ".lora_B")))
            if parameter.requires_grad or author_adapter:
                state[prefix + name] = parameter if keep_vars else parameter.detach()
        return state

    def forward(self, data, data_samples=None, mode="loss"):
        if mode not in ("loss", "predict"):
            raise ValueError(f"Unsupported mode: {mode}")
        data = dict(data)
        labels = data.pop("target_label_ids")
        samples, patients = data.pop("sample_ids"), data.pop("patient_ids")
        names = data.pop("aux_phase_names")
        data.pop("aux_phase_valid")
        coverage = data.pop("v16_patch_valid")
        data.pop("v16_patch_contrast")
        data.pop("v16_fov_mm")
        pixels, truth = data.pop("g_pixel_values"), data.pop("masks")
        frames = data.pop("frames_per_batch")
        if frames != [1] * len(labels) or len(pixels) != len(labels):
            raise ValueError("Expected one LAP grounding slice per sample.")

        with capture_phase_grids(lingshu_visual(self.mllm), data["image_grid_thw"]) as phase_grids:
            language = self.mllm(data, data_samples, mode="loss")
        hidden = language.hidden_states[-1]
        seg = data["input_ids"] == self.seg_token_idx
        counts = seg.sum(dim=1).tolist()
        if counts != [len(ids) for ids in labels] or counts != [len(mask) for mask in truth] or not all(counts):
            raise ValueError(f"SEG/target count mismatch: {counts}")
        image_ids = torch.arange(len(pixels), device=hidden.device).repeat_interleave(
            torch.as_tensor(counts, device=hidden.device))

        backend = self.grounding_encoder
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            prompts = self.text_hidden_fcs(hidden[seg])
            backbone = backend.encode_lap(pixels)
            lap = backbone["backbone_fpn"][-1]
            fused_maps, supports, reports = [], [], []
            for grids, phase_names, valid in zip(phase_grids, names, coverage, strict=True):
                valid = valid.to(device=grids.device, dtype=torch.bool)
                fused, report = self.sparsela_fusion(grids, phase_names, valid, lap.shape[-2:])
                aux_support = valid[0] & valid[1:].any(dim=0)
                fused_maps.append(fused)
                supports.append(F.interpolate(aux_support[None].float(), size=lap.shape[-2:],
                                              mode="nearest").bool())
                reports.append(report)
            deltas = self.target_residual(torch.cat(fused_maps), lap, prompts, image_ids, torch.cat(supports))
            correction = deltas.flatten(2).permute(2, 0, 1).contiguous()
            with add_dendritic_features(backend.native.transformer.encoder, correction):
                output = backend(pixels, image_ids, prompts, truth if mode == "loss" else None,
                                 backbone_out=backbone)

        if mode == "loss":
            diagnostics = {key: torch.stack([report[key] for report in reports]).mean()
                           for key in reports[0]}
            return dict(llm_loss=language.loss, loss_medsam3=output, **diagnostics)

        canvas = (256, 256)
        image_sizes = [tuple(masks.shape[-2:]) for masks in truth for _ in masks]
        predictions = backend.semantic_masks(output, image_sizes, canvas)
        gt = torch.cat([F.interpolate(masks[:, None].float(), size=canvas, mode="nearest")[:, 0]
                        for masks in truth])
        return self._pack_validation_predictions(
            predictions, gt, labels, frames, samples, patients,
            self._seg_token_prediction_stats(language.logits, data["labels"]))
