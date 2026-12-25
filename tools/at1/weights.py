"""Load a trusted V18 trainable state on top of its pretrained backbones."""
from pathlib import Path
import json
from v18_at1.labels import ACTIVE_LABELS
from projects.sa2va.v18_retrain_plan import BEST_FILENAMES, validation_steps


def resolve(root, explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("Expected a checkpoint file")
        return path
    matches = []
    for receipt in Path(root).glob("*/v18_retrain_best.json"):
        info = json.loads(receipt.read_text(encoding="utf8")).get("organ", {})
        path = receipt.parent / BEST_FILENAMES["organ"]
        if info.get("policy") == "AT1" and info.get("label_ids") == sorted(ACTIVE_LABELS) and path.is_file():
            matches.append(path)
    if len(matches) != 1:
        raise ValueError("Specify one --checkpoint file")
    return matches[0]


def load_weights(model, checkpoint):
    import torch
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = payload["meta"]
    if (meta.get("kind") not in BEST_FILENAMES or meta.get("filename") != BEST_FILENAMES[meta["kind"]]
            or meta.get("iteration") not in validation_steps(False)):
        raise ValueError("Expected V18 trainable checkpoint metadata")
    if "label_ids" in meta:
        if meta["label_ids"] != sorted(ACTIVE_LABELS) or meta.get("policy") != "AT1":
            raise ValueError("Incompatible AT1 checkpoint")
    elif meta["iteration"] != 95000 or meta["kind"] not in ("organ", "balanced"):
        raise ValueError("Expected an explicit V18 95k reference checkpoint")
    state = payload["state_dict"]
    required = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not required or set(state) != set(required) or meta["tensors"] != len(required):
        raise ValueError(f"Trainable tensor mismatch. Missing={sorted(required.keys()-state.keys())[:5]}, "
                         f"unexpected={sorted(state.keys()-required.keys())[:5]}")
    for name, param in required.items():
        value = state[name]
        if not torch.is_tensor(value) or value.shape != param.shape or not value.is_floating_point():
            raise ValueError(f"Invalid tensor {name}")
    bad = model.load_state_dict(state, strict=False)
    if bad.unexpected_keys or (required.keys() & set(bad.missing_keys)):
        raise RuntimeError("Not all trainable V18 parameters were restored.")
    print(f"AT1_CHECKPOINT=PASS; ITER={meta['iteration']}; TENSORS={len(required)}; KIND={meta['kind']}", flush=True)
    return meta
