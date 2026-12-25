"""SparseLA-m sequence mixer from Table S4 of Yao et al.

Leading dimensions index independent sequences. Each head uses a square
matrix state that starts at zero on every forward pass.
"""

import torch
from torch import nn
from torch.nn import functional as F


class SparseLAM(nn.Module):
    def __init__(self, width, heads=4, top_k=4):
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads:
            raise ValueError("SparseLA-m width must be positive and divisible by heads")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        if not 1 <= top_k <= self.head_width:
            raise ValueError("SparseLA-m top_k must fit the per-head key width")
        self.top_k = top_k
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.retention = nn.Linear(width, width, bias=False)
        self.output_gate = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, tokens, valid=None, *, last_only=False):
        """Mix tokens shaped [..., sequence, width] with an optional boolean mask.

        Masked steps leave the state unchanged and emit zero. With last_only,
        return the output of the last position as [..., width].
        """
        if tokens.ndim < 2 or not tokens.shape[-2] or tokens.shape[-1] != self.width:
            raise ValueError("SparseLA-m expects a nonempty [..., sequence, width] tensor")
        if valid is None:
            valid = torch.ones(tokens.shape[:-1], device=tokens.device, dtype=torch.bool)
        if valid.shape != tokens.shape[:-1] or valid.dtype != torch.bool or valid.device != tokens.device:
            raise ValueError("SparseLA-m mask must be boolean on the input device with shape [..., sequence]")

        # Also discard nonfinite placeholder values at masked positions.
        tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0)
        head_shape = (*tokens.shape[:-1], self.heads, self.head_width)
        weights = self.key(tokens).reshape(head_shape).float().softmax(dim=-1)
        top_weights, rows = weights.topk(self.top_k, dim=-1)
        keys = torch.zeros_like(weights).scatter(-1, rows, top_weights)
        keys = keys.masked_fill(~valid[..., None, None], 0)
        values = self.value(tokens).reshape(head_shape).float()
        retention = self.retention(tokens).reshape(head_shape).float().sigmoid()
        retention = torch.where(keys.ne(0), retention, 1.0)

        read_tokens = tokens[..., -1:, :] if last_only else tokens
        read_valid = valid[..., -1:] if last_only else valid
        queries = self.query(read_tokens).unflatten(-1, (self.heads, self.head_width))
        output_gates = self.output_gate(read_tokens).float()
        state = keys.new_zeros((*tokens.shape[:-2], self.heads, self.head_width, self.head_width))
        outputs = []

        # Keep both the matrix state and matrix read in FP32 under mixed precision.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            for step, (key, value, keep) in enumerate(
                zip(keys.unbind(-3), values.unbind(-3), retention.unbind(-3))
            ):
                state = torch.addcmul(state * keep.unsqueeze(-1), key.unsqueeze(-1), value.unsqueeze(-2))
                if not last_only:
                    query = queries.select(-3, step).float().unsqueeze(-2)
                    outputs.append((query @ state).squeeze(-2))
            if last_only:
                query = queries.select(-3, 0).float().unsqueeze(-2)
                outputs.append((query @ state).squeeze(-2))
            reads = torch.stack(outputs, dim=-3).flatten(-2)
            gated = reads * F.silu(output_gates)

        output = self.output(gated.to(queries.dtype)).masked_fill(~read_valid.unsqueeze(-1), 0)
        return output.squeeze(-2) if last_only else output
