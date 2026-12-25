"""Generate a separate MedSAM3 visual residual for each Lingshu SEG prompt."""

import torch
from torch import nn
from torch.nn import functional as F


class TargetConditionedResidual(nn.Module):
    def __init__(self, fusion_dim, sam_dim, width=64):
        super().__init__()
        self.fused_projection = nn.Conv2d(fusion_dim, width, 1, bias=False)
        self.lap_projection = nn.Conv2d(sam_dim, width, 1, bias=False)
        self.visual_norm = nn.GroupNorm(1, width)
        self.prompt = nn.Linear(sam_dim, 2 * width)
        self.output = nn.Conv2d(width, sam_dim, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, fused, lap, prompts, image_ids, support):
        """Project the visual maps once per slice, then modulate them per prompt."""
        if (fused.ndim != 4 or lap.ndim != 4 or fused.shape[0] != lap.shape[0]
                or fused.shape[-2:] != lap.shape[-2:] or prompts.ndim != 2
                or image_ids.shape != (len(prompts),)
                or support.shape != (len(lap), 1, *lap.shape[-2:])
                or support.dtype != torch.bool):
            raise ValueError("Expected matching V18 LAP grids, target indices and coverage.")

        shared = self.visual_norm(self.fused_projection(fused) + self.lap_projection(lap))
        target_features = shared.index_select(0, image_ids)
        covered = support.index_select(0, image_ids)
        scale, shift = self.prompt(prompts).tanh().chunk(2, dim=-1)
        conditioned = target_features * (1 + scale[..., None, None]) + shift[..., None, None]
        return self.output(F.silu(conditioned)).masked_fill(~covered, 0)
