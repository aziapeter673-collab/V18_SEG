"""V18 Retrain AT1. Only PyTorch is needed for fusion."""
import torch
from torch.nn import functional as F

from .labels import ORGAN_IDS, ACTIVE_LABELS

SCALES = (1.0, 1.08, 1.16)
SPECIAL = frozenset((4, 11))
DEFAULT_WEIGHTS = (0.50, 0.25, 0.25)
SPECIAL_WEIGHTS = (0.20, 0.30, 0.50)


@torch.no_grad()
def fuse_at1(views, original, labels):
    """Fuse three LAP-aligned (float32 [N,H,W], bool [H,W]) pairs.

    original is the native boolean mask tensor [N,256,256].
    Label IDs follow the request order. Repeated slots use -1.
    """
    labels = tuple(int(x) for x in labels)
    if not labels or set(labels) - ACTIVE_LABELS - {-1}:
        raise ValueError("Invalid V18 label IDs")
    if len(views) != 3 or original.shape != (len(labels), 256, 256) or original.dtype != torch.bool:
        raise ValueError("Expected three views and boolean masks on the 256 x 256 canvas")
    shape = views[0][0].shape
    for prob, covered in views:
        if (prob.shape != shape or prob.ndim != 3 or prob.shape[0] != len(labels)
                or prob.dtype != torch.float32 or covered.shape != shape[1:]
                or covered.dtype != torch.bool or prob.device != original.device
                or covered.device != original.device):
            raise ValueError("Expected aligned probabilities and boolean coverage on one device")
    if not views[0][1].all():
        raise ValueError("Native view must cover the full grid")

    def decode(weights):
        num = sum(w * p.masked_fill(~c, 0) for w, (p, c) in zip(weights, views, strict=True))
        den = sum(w * c for w, (_, c) in zip(weights, views, strict=True))
        return F.interpolate((num / den)[None], size=(256, 256), mode="nearest")[0] > 0.50

    organ = torch.tensor([x in ORGAN_IDS for x in labels], device=original.device)[:, None, None]
    special = torch.tensor([x in SPECIAL for x in labels], device=original.device)[:, None, None]
    organs = torch.where(special, decode(SPECIAL_WEIGHTS), decode(DEFAULT_WEIGHTS))
    return torch.where(organ, organs, original)


@torch.no_grad()
def predict_at1(model, batches):
    """Run one slice using three prepared V18 validation batches, in SCALES order.

    Requires the full research environment. Use a single caller per model because
    predict_view temporarily replaces the grounding backend's mask readout.
    """
    from projects.sa2va.v18_retrain_masks import predict_sample
    if model.training:
        raise ValueError("Call model.eval() before inference")
    return predict_sample(model, batches, model.grounding_encoder)["pred_masks"]
