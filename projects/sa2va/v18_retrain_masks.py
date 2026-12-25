"""Decode three proposal sets, restore the LAP field of view and fuse organ probabilities."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
from torchvision.ops import nms

from projects.sa2va.v16_protocol import ACTIVE_LABELS
from .v18_retrain_plan import CANVAS, NMS_IOU, ORGAN_IDS, PIXEL_THRESHOLD, SCALES, SCORE_THRESHOLDS
from v18_at1 import fuse_at1


def to_canvas(maps):
    return F.interpolate(maps[None], size=CANVAS, mode="nearest")[0]


def restore_grid(size, scale, device):
    if scale == 1.0:
        return None, torch.ones(size, device=device, dtype=torch.bool)
    # Forward zoom reads original normalized coordinates at x / scale.
    # Returning a probability map to the original LAP grid reads at x * scale.
    affine = torch.tensor([[[scale, 0, 0], [0, scale, 0]]], dtype=torch.float32, device=device)
    grid = F.affine_grid(affine, (1, 1, *size), align_corners=False)
    return grid, (grid[0].abs() <= 1).all(dim=-1)


def restore_probabilities(views, size, grid, covered):
    output = torch.zeros(size, device=views.device, dtype=torch.float32)
    for chunk in views.split(16):
        logits = chunk.float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite MedSAM3 mask logits in AT1.")
        resized = F.interpolate(logits[None], size=size, mode="bilinear", align_corners=False)
        output = torch.maximum(output, resized[0].amax(dim=0).sigmoid())
    if grid is not None:
        output = F.grid_sample(output[None, None], grid, mode="bilinear",
                               padding_mode="border", align_corners=False)[0, 0]
    return output.masked_fill(~covered, 0)


def decode_probabilities(output, sizes, labels, scale):
    scores = output["pred_logits"].float().sigmoid().squeeze(-1)
    boxes = output["pred_boxes_xyxy"].float()
    masks = output["pred_masks"]
    if (scores.ndim != 2 or masks.ndim != 4 or masks.shape[:2] != scores.shape
            or boxes.shape != (*scores.shape, 4) or len(scores) != len(labels)
            or len(scores) != len(sizes) or len(set(map(tuple, sizes))) != 1
            or set(labels) - ACTIVE_LABELS - {-1} or scale not in SCALES):
        raise ValueError("AT1 expects one LAP shape and aligned MedSAM3 proposals.")
    if not (torch.isfinite(scores).all() and torch.isfinite(boxes).all()):
        raise FloatingPointError("Non-finite MedSAM3 detection output in AT1.")

    size = tuple(sizes[0])
    grid, covered = restore_grid(size, scale, masks.device)
    probabilities = torch.zeros((len(labels), *size), device=masks.device, dtype=torch.float32)
    for index, (score, box, mask, label) in enumerate(zip(scores, boxes, masks, labels, strict=True)):
        if scale > 1.0 and label not in ORGAN_IDS:
            continue
        thresholds = (SCORE_THRESHOLDS[0],) if label == -1 else SCORE_THRESHOLDS
        previous_count = 0
        for threshold in thresholds:
            selected = torch.nonzero(score > threshold, as_tuple=True)[0]
            if len(selected) == previous_count:
                continue
            previous_count = len(selected)
            keep = selected[nms(box[selected], score[selected], NMS_IOU)]
            if label == -1:
                # Keep V18's native mask readout for repeated requests.
                selected_masks = (mask[keep] > 0).float()
                resized = F.interpolate(selected_masks[None], size=size, mode="bilinear", align_corners=False)
                prob = resized[0].amax(dim=0)
            else:
                prob = restore_probabilities(mask[keep], size, grid, covered)
            probabilities[index] = prob
            if (to_canvas(prob[None]) > PIXEL_THRESHOLD).any():
                break
    return probabilities, covered


def predict_view(model, batch, scale, *, backend):
    if backend.score_threshold != SCORE_THRESHOLDS[0] or backend.nms_threshold != NMS_IOU:
        raise ValueError("AT1 expects the original MedSAM3 candidate and NMS settings.")
    (ids,) = batch["data"]["target_label_ids"]
    labels = ids.reshape(-1).tolist()
    result = None

    def decode(output, sizes, canvas):
        nonlocal result
        if result is not None or tuple(canvas) != CANVAS:
            raise RuntimeError("Expected one MedSAM3 readout per view on the V18 canvas.")
        probabilities, covered = decode_probabilities(output, sizes, labels, scale)
        binary = to_canvas(probabilities) > PIXEL_THRESHOLD
        result = (probabilities, covered, binary)
        return binary

    with patch.object(backend, "semantic_masks", new=decode):
        (sample,) = model.val_step(batch)
    if (result is None or sample["target_label_ids"].reshape(-1).tolist() != labels
            or sample["pred_masks"].dtype != torch.bool or not torch.equal(sample["pred_masks"], result[2])):
        raise RuntimeError("AT1 received a different set of V18 masks or requests.")
    return sample, result[:2]


@torch.no_grad()
def predict_sample(model, batches, backend):
    """Single AT1 path for training validation, standalone evaluation and inference."""
    if len(batches) != len(SCALES):
        raise ValueError("Expected three ordered views")
    views = []
    for scale, batch in zip(SCALES, batches, strict=True):
        sample, view = predict_view(model, batch, scale, backend=backend)
        if not views:
            base = sample
        elif (sample["sample_id"] != base["sample_id"]
              or sample["patient_id"] != base["patient_id"]
              or not torch.equal(sample["target_label_ids"], base["target_label_ids"])
              or not torch.equal(sample["gt_masks"], base["gt_masks"])):
            raise ValueError("Unpaired views or targets")
        views.append(view)
    labels = base["target_label_ids"].reshape(-1).tolist()
    native = base["pred_masks"]
    masks = fuse_at1(views, native, labels)
    for i, label in enumerate(labels):
        if label not in ORGAN_IDS and not torch.equal(masks[i], native[i]):
            raise RuntimeError("Unexpected change to native mask")
    return dict(base, pred_masks=masks)
