"""Sa2VA variant that loads a trusted MMEngine fine-tuning checkpoint.

The parent class creates PEFT/LoRA modules near the end of ``__init__``.  A
checkpoint saved after fine-tuning must therefore be loaded only after the
parent constructor has finished; otherwise the LoRA tensors do not exist yet.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping
from pathlib import Path

import torch

from .sa2va import Sa2VAModel


class Sa2VAFinetuneModel(Sa2VAModel):
    """Load a trusted single-file MMEngine checkpoint after LoRA creation."""

    def __init__(self, finetune_pth=None, **kwargs):
        super().__init__(**kwargs)
        if finetune_pth:
            self._load_finetune_checkpoint(finetune_pth)

    def _load_finetune_checkpoint(self, checkpoint_path):
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)

        # The checkpoint is produced by this trusted MMEngine training job and
        # contains HistoryBuffer metadata.  PyTorch 2.6's weights-only loader
        # cannot deserialize that metadata, hence the explicit trusted load.
        checkpoint = torch.load(
            str(path), map_location="cpu", weights_only=False
        )
        if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif isinstance(checkpoint, Mapping) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
        if not isinstance(state_dict, Mapping):
            raise TypeError(
                f"Checkpoint state must be a mapping, got {type(state_dict)!r}"
            )

        state_keys = tuple(state_dict)
        families = {
            "lora": tuple(k for k in state_keys if "lora_" in k),
            "modules_to_save": tuple(
                k for k in state_keys if "modules_to_save" in k
            ),
            "sam_decoder": tuple(
                k for k in state_keys
                if "grounding_encoder.sam2_model.sam_mask_decoder" in k
            ),
            "text_hidden_fcs": tuple(
                k for k in state_keys if "text_hidden_fcs." in k
            ),
        }
        empty_families = [name for name, keys in families.items() if not keys]
        if empty_families:
            raise RuntimeError(
                "Fine-tuning checkpoint is missing required tensor families: "
                + ", ".join(empty_families)
            )

        incompatible = self.load_state_dict(state_dict, strict=False)
        unexpected = set(incompatible.unexpected_keys)
        if unexpected:
            preview = sorted(unexpected)[:10]
            raise RuntimeError(
                f"Fine-tuning checkpoint has {len(unexpected)} unmatched "
                f"tensors; first keys: {preview}"
            )

        matched_count = len(state_keys) - len(unexpected)
        print(f"FINETUNE_CHECKPOINT = {path}")
        print(f"FINETUNE_TENSORS_MATCHED = {matched_count}/{len(state_keys)}")
        for name, keys in families.items():
            print(f"FINETUNE_{name.upper()} = {len(keys)}")
        print("FINETUNE_CHECKPOINT_LOAD = OK")

        del checkpoint, state_dict
        gc.collect()
