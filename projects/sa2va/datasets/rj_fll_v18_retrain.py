"""Synchronized center zoom on the already aligned LAP plane."""

import numpy as np
from PIL import Image
import torch

from .rj_fll_v16 import RJFLLV16Dataset, v16_collect_fn
from ..v18_retrain_plan import SCALES


def zoom_phases(images, coverage, scale):
    """Use the same half-pixel-centered affine on images and their coverage."""
    width, height = images[0].size
    ratio = 1.0 / scale
    affine = (ratio, 0, (1 - ratio) * width / 2, 0, ratio, (1 - ratio) * height / 2)
    transformed, valid = [], []
    for image, mask in zip(images, coverage, strict=True):
        if image.size != (width, height) or mask.shape != (height, width):
            raise ValueError("AT1 expects all phases to be aligned on the LAP grid.")
        transformed.append(image.transform(image.size, Image.Transform.AFFINE, affine,
                                           resample=Image.Resampling.BILINEAR))
        fraction = Image.fromarray(mask.astype(np.float32)).transform(
            image.size, Image.Transform.AFFINE, affine, resample=Image.Resampling.BILINEAR)
        # A location is valid only if the entire intensity interpolation footprint was covered.
        valid.append(np.asarray(fraction) >= 1.0 - 1e-6)
    return transformed, valid


class RJFLLRetrainValDataset(RJFLLV16Dataset):
    """Keep V18 prompts, label draws and masks and alter only the image views."""

    def __getitem__(self, index):
        return self.prepare_views(index)

    def prepare_views(self, index):
        self._at1_aligned = None
        self._at1_scale = SCALES[0]
        try:
            original = super().prepare_data(index)
            views = [original]
            for scale in SCALES[1:]:
                self._at1_scale = scale
                view = super().prepare_data(index)
                if (view["sample_id"] != original["sample_id"]
                        or view["patient_id"] != original["patient_id"]
                        or not torch.equal(torch.as_tensor(view["input_ids"]), torch.as_tensor(original["input_ids"]))
                        or view["aux_phase_names"] != original["aux_phase_names"]
                        or not torch.equal(view["target_label_ids"], original["target_label_ids"])
                        or not torch.equal(view["masks"], original["masks"])):
                    raise RuntimeError("The AT1 views did not preserve the prompts and original masks.")
                views.append(view)
            return views
        finally:
            self._at1_scale = 1.0
            self._at1_aligned = None

    def _load_phase_images(self, record, reference_z, primary_image):
        scale = getattr(self, "_at1_scale", 1.0)
        key = (record["sample_id"], reference_z)
        if scale == 1.0:
            images = super()._load_phase_images(record, reference_z, primary_image)
            self._at1_aligned = (key, self._patch_inputs, self.dce_phases)
            return images

        cached_key, (images, coverage, fov), phases = self._at1_aligned
        if cached_key != key or primary_image.size != images[0].size:
            raise RuntimeError("AT1 cannot reuse aligned images from a different slice.")
        images, coverage = zoom_phases(images, coverage, scale)
        self.dce_phases = phases
        self._aux_phase_valid = [True] * len(phases)
        self._patch_inputs = (images, coverage, fov / scale)
        return images


def retrain_val_collect_fn(instances, **kwargs):
    (views,) = instances
    if len(views) != len(SCALES):
        raise ValueError("Expected all three AT1 views of one validation slice.")
    return {"views": [v16_collect_fn([item], **kwargs) for item in views]}
