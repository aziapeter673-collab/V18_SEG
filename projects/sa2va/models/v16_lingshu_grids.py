"""Restore per-sequence 2D grids from Lingshu's pre-merger vision features."""

from contextlib import contextmanager

import torch


def lingshu_visual(mllm):
    owner = mllm.model
    if hasattr(owner, "get_base_model"):
        owner = owner.get_base_model()
    visual = getattr(owner, "visual", None)
    if visual is None:
        visual = getattr(getattr(owner, "model", None), "visual", None)
    if visual is None or not hasattr(visual, "get_window_index") or not hasattr(visual, "merger"):
        raise TypeError("V16 requires the Lingshu Qwen2.5-VL windowed vision encoder.")
    if any(parameter.requires_grad for parameter in visual.parameters()):
        raise ValueError("V16 expects a frozen Lingshu visual encoder.")
    return visual


def restore_grids(hidden, grids, window_index, merge_size):
    """Undo window ordering and the processor's spatial merge-group packing."""
    unit = merge_size ** 2
    if (hidden.ndim != 2 or any(t != 1 or min(h, w) < 1 or h % merge_size or w % merge_size
                                 for t, h, w in grids)):
        raise ValueError("V16 expects complete 2D pre-merger grids.")
    patch_count = sum(h * w for _, h, w in grids)
    if hidden.shape[0] != patch_count or window_index.numel() * unit != patch_count:
        raise ValueError("Vision window order does not match the patch grids.")
    channels = hidden.shape[-1]
    inverse = torch.argsort(window_index).to(hidden.device)
    ordered = hidden.detach().reshape(-1, unit, channels).index_select(0, inverse)
    cursor = 0
    results = []
    for _, height, width in grids:
        rows, cols = height // merge_size, width // merge_size
        groups = ordered[cursor:cursor + rows * cols]
        packed = groups.reshape(rows, cols, merge_size, merge_size, channels)
        results.append(packed.permute(4, 0, 2, 1, 3).reshape(channels, height, width))
        cursor += rows * cols
    return results


@contextmanager
def capture_phase_grids(visual, sample_grids):
    grids = torch.cat(sample_grids).detach().cpu()
    window_index, _ = visual.get_window_index(grids)
    rows = grids.tolist()
    result = []

    def collect(_module, args):
        if result:
            raise RuntimeError("Expected one Lingshu visual merger call.")
        restored = restore_grids(args[0], rows, window_index, visual.spatial_merge_size)
        cursor = 0
        for grids_in_sample in sample_grids:
            count = len(grids_in_sample)
            result.append(torch.stack(restored[cursor:cursor + count]))
            cursor += count

    handle = visual.merger.register_forward_pre_hook(collect)
    try:
        yield result
        if len(result) != len(sample_grids):
            raise RuntimeError("Lingshu pre-merger features were not available.")
    finally:
        handle.remove()
