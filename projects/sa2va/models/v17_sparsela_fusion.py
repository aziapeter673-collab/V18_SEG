"""Apply three complete SparseLA-m operators to registered MRI patch sequences."""

import torch
from torch import nn
from torch.nn import functional as F

from ..v16_protocol import PHASES
from .v17_sparsela import SparseLAM


T1_ORDER = ("preartery", "pv", "delay", "ip", "op", "lap")
T2_ORDER = ("t2", "dwi(b0)", "dwi(b1)", "adc")


class HierarchicalSparseLAFusion(nn.Module):
    """Fuse each LAP patch's sequence features into a target-independent map."""

    def __init__(self, vision_dim, sam_dim, width=64, heads=4, top_k=4):
        super().__init__()
        self.vision_norm = nn.LayerNorm(vision_dim)
        self.phase_projection = nn.Linear(vision_dim, width)
        self.phase_embedding = nn.Embedding(len(PHASES), width)
        self.t2_summary = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.t2_summary)

        self.t1 = SparseLAM(width, heads, top_k)
        self.t2 = SparseLAM(width, heads, top_k)
        self.between = SparseLAM(width, heads, top_k)
        self.group_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)
        self.mask_features = nn.Conv2d(width, sam_dim, 1, bias=False)
        nn.init.zeros_(self.mask_features.weight)

        self._t1_indices = tuple(PHASES.index(name) for name in T1_ORDER)
        self._t2_indices = tuple(PHASES.index(name) for name in T2_ORDER)

    def forward(self, phase_features, names, coverage, output_size):
        if (phase_features.ndim != 4 or not names or names[0] != "lap"
                or len(names) != len(set(names)) or set(names) - set(PHASES)
                or len(names) != len(phase_features)
                or coverage.shape != (len(names), 1, *phase_features.shape[-2:])):
            raise ValueError("Unexpected V17 MRI grid, coverage or sequence metadata.")

        device = phase_features.device
        phase_ids = torch.tensor([PHASES.index(name) for name in names], device=device)
        valid = coverage[:, 0].to(device=device, dtype=torch.bool)
        valid = valid & valid[0]
        patches = phase_features.permute(0, 2, 3, 1).masked_fill(~valid[..., None], 0)
        tokens = self.phase_projection(self.vision_norm(patches))
        embeddings = self.phase_embedding(phase_ids).to(tokens.dtype)
        tokens = tokens + embeddings[:, None, None, :]

        slots = tokens.new_zeros((len(PHASES), *tokens.shape[1:])).index_copy(0, phase_ids, tokens)
        slot_valid = valid.new_zeros((len(PHASES), *valid.shape[1:])).index_copy(0, phase_ids, valid)

        t1_indices = list(self._t1_indices)
        t1_valid = slot_valid[t1_indices].permute(1, 2, 0)
        t1_tokens = slots[t1_indices].permute(1, 2, 0, 3)
        t1_lap = self.t1(t1_tokens, t1_valid, last_only=True)
        t1_aux_valid = t1_valid[..., :-1].any(dim=-1)

        t2_indices = list(self._t2_indices)
        t2_valid = slot_valid[t2_indices].permute(1, 2, 0)
        t2_present = t2_valid.any(dim=-1)
        t2_tokens = slots[t2_indices].permute(1, 2, 0, 3)
        summary = self.t2_summary.to(tokens.dtype).expand(*tokens.shape[1:3], 1, -1)
        t2_group = self.t2(
            torch.cat((t2_tokens, summary), dim=-2),
            torch.cat((t2_valid, t2_present[..., None]), dim=-1),
            last_only=True,
        )

        groups = self.group_norm(torch.stack((t2_group, t1_lap), dim=-2))
        group_valid = torch.stack((t2_present, t1_valid[..., -1]), dim=-1)
        fused = self.between(groups, group_valid, last_only=True)
        fused = torch.where(t2_present[..., None], fused, t1_lap)

        # Resize into the native MedSAM3 encoder grid and leave unsupported positions unchanged.
        supports_aux = t1_aux_valid | t2_present
        features = self.output_norm(fused).permute(2, 0, 1).unsqueeze(0)
        delta = self.mask_features(features).float() * supports_aux[None, None]
        delta = F.interpolate(delta, size=output_size, mode="bilinear", align_corners=False)
        support = F.interpolate(
            supports_aux[None, None].float(), size=output_size, mode="nearest",
        )
        return delta * support, {
            "v17_t1_aux_coverage": t1_aux_valid.float().mean(),
            "v17_t2_coverage": t2_present.float().mean(),
            "v17_fused_coverage": supports_aux.float().mean(),
        }
