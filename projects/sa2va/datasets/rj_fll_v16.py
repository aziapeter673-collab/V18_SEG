"""Sample the auxiliary NIfTIs on the native LAP plane and keep valid coverage."""

import json

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import torch
import torch.nn.functional as F

from .rj_fll_aux_joint import RJFLLAuxJointDataset, aux_joint_collect_fn
from ..v16_protocol import PHASES
from v18_at1.labels import eligible_targets


def affine_in_mm(volume):
    units, _ = volume.header.get_xyzt_units()
    scale = {"meter": 1000.0, "micron": 0.001}.get(units, 1.0)
    affine = np.asarray(volume.affine, dtype=np.float64).copy()
    affine[:3] *= scale
    return affine


def sample_lap_plane(lap_affine, moving, lap_shape, z):
    """Trilinear sampling of a 2D LAP plane in the moving volume's coordinates."""
    if moving.ndim != 3 or not all(moving.shape):
        raise ValueError(f"Expected a nonempty 3D auxiliary volume, got {moving.shape}")
    transform = np.linalg.solve(affine_in_mm(moving), lap_affine)
    # Inherit the LAP display orientation (np.rot90, k=1).
    width, height = lap_shape[:2]
    x = np.arange(width, dtype=np.float64)[None, :]
    y = np.arange(height - 1, -1, -1, dtype=np.float64)[:, None]
    coordinates = (transform[:3, 0, None, None] * x
                   + transform[:3, 1, None, None] * y
                   + (transform[:3, 2] * z + transform[:3, 3])[:, None, None])
    upper = np.asarray(moving.shape, dtype=np.float64) - 1
    covered = ((coordinates >= -1e-5) & (coordinates <= upper[:, None, None] + 1e-5)).all(axis=0)
    plane = np.full((height, width), np.nan, dtype=np.float32)
    if covered.any():
        inside = np.clip(coordinates[:, covered], 0.0, upper[:, None])
        first = int(np.floor(inside[2].min()))
        last = int(np.ceil(inside[2].max()))
        # Only materialize the z slab intersecting this plane. The source stays read-only.
        slab = np.asarray(moving.dataobj[:, :, first:last + 1], dtype=np.float32)
        inside[2] -= first
        plane[covered] = map_coordinates(slab, inside, order=1, mode="nearest", prefilter=False)
    return plane, np.isfinite(plane)


def patch_metadata(images, coverage, height, width, training):
    """Project coverage and within-sequence contrast onto the pre-merger patch grid."""
    valid = []
    local_contrast = []
    for image, mask in zip(images, coverage):
        mask_image = Image.fromarray(mask.astype(np.float32))
        grid = np.array(mask_image.resize((width, height), Image.Resampling.BOX))
        valid.append(torch.from_numpy(grid >= 1.0 - 1e-6)[None])
        if training:
            # Four quadrants per vision patch. Remove the surrounding patch mean.
            small = image.getchannel(0).resize((width * 2, height * 2), Image.Resampling.BOX)
            quadrants = torch.from_numpy(np.array(small)).float().reshape(height, 2, width, 2)
            quadrants = quadrants.permute(1, 3, 0, 2).reshape(4, height, width) / 255.0
            patch_mean = quadrants.mean(dim=0, keepdim=True)
            context = F.avg_pool2d(patch_mean, 3, stride=1, padding=1, count_include_pad=False)
            local_contrast.append(quadrants - context)
    return torch.stack(valid), (torch.stack(local_contrast) if training else None)


class RJFLLV16Dataset(RJFLLAuxJointDataset):
    def __init__(self, phases=PHASES, **kwargs):
        if tuple(phases) != PHASES:
            raise ValueError("V16 expects its fixed MRI sequence order.")
        # The parent enumerates phases only in its original reader, which V16 replaces below.
        super().__init__(**kwargs)
        self.all_phase_order = PHASES
        self.dce_phases = PHASES
        self._patch_inputs = None

    def _build_or_load_primary_offsets(self, cache_dir):
        offsets = super()._build_or_load_primary_offsets(cache_dir)
        keep = []
        with self.annotation_file.open("rb") as stream:
            for offset in offsets:
                stream.seek(int(offset))
                keep.append(bool(eligible_targets(json.loads(stream.readline()))))
        self.skipped_empty_slices = len(offsets) - sum(keep)
        return offsets[np.asarray(keep, dtype=np.bool_)]

    def _select_targets(self, record, rng=None):
        # Use the same vocabulary before sampling on every split.
        scoped = dict(record, targets=eligible_targets(record), hierarchical_union_targets=[])
        return super()._select_targets(scoped, rng=rng)

    def _load_phase_images(self, record, reference_z, primary_image):
        study = record["study_id"]
        reference = nib.load(str(self._phase_image_path(study, "lap")))
        lap_affine = affine_in_mm(reference)
        fov = np.linalg.norm(lap_affine[:3, :2], axis=0) * np.asarray(reference.shape[:2])
        if not np.isfinite(fov).all() or (fov <= 0).any():
            raise ValueError(f"Invalid LAP spatial grid for {study}")
        images = [primary_image]
        masks = [np.ones((primary_image.height, primary_image.width), dtype=np.bool_)]
        active = ["lap"]
        for phase in PHASES[1:]:
            try:
                path = self._phase_image_path(study, phase)
            except FileNotFoundError:
                continue
            plane, covered = sample_lap_plane(lap_affine, nib.load(str(path)), reference.shape, reference_z)
            signal = plane[covered]
            if not len(signal) or signal.max() == signal.min():
                continue
            images.append(self._mri_slice_to_pil(plane))
            masks.append(covered)
            active.append(phase)
        self.dce_phases = tuple(active)
        self._aux_phase_valid = [True] * len(active)
        self._patch_inputs = (images, masks, fov)
        return images

    def _multiphase_instruction(self, language):
        order = ", ".join(f"image {i + 1} is {phase}" for i, phase in enumerate(self.dce_phases))
        return (f"MRI images from the same study: {order}. The first image is the LAP reference. "
                "Use auxiliary sequences as context where available. Segment only image 1.")

    def _expand_video_tokens(self, conversations, num_frame_tokens, num_total_tokens):
        if len(self.dce_phases) == 1:
            # The parent's one-image path has already expanded the LAP tokens.
            return conversations
        return super()._expand_video_tokens(conversations, num_frame_tokens, num_total_tokens)

    def prepare_data(self, index):
        try:
            item = super().prepare_data(index)
            images, masks, fov = self._patch_inputs
            grids = item["image_grid_thw"].tolist()
            if len(grids) != len(images) or any(row != grids[0] for row in grids) or grids[0][0] != 1:
                raise ValueError(f"V16 requires corresponding 2D visual grids: {grids}")
            _, height, width = grids[0]
            valid, contrast = patch_metadata(images, masks, height, width, training=self.split == "train")
            item["v16_patch_valid"] = valid
            item["v16_patch_contrast"] = contrast
            item["v16_fov_mm"] = torch.tensor(fov, dtype=torch.float32)
            return item
        finally:
            self._patch_inputs = None


def v16_collect_fn(instances, **kwargs):
    batch = aux_joint_collect_fn(instances, **kwargs)
    for field in ("v16_patch_valid", "v16_patch_contrast", "v16_fov_mm"):
        batch["data"][field] = [example[field] for example in instances]
    return batch
