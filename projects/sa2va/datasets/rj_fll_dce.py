"""Four-phase DCE input with late arterial phase as the segmentation target.

The Qwen/Lingshu branch sees four DCE slices jointly, in this fixed order:

    lap (primary), preartery, pv, delay

Only the primary LAP image is passed to SAM2 and only the LAP mask is used as
ground truth.  Consequently the existing Sa2VA model and RJFLL validation
metric continue to see exactly one grounding frame per sample, while the
language embedding used by SAM2 is conditioned on all four DCE images.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from mmengine import print_log
from PIL import Image

from .rj_fll import RJFLLSa2VADataset, _source_fingerprint


_PHASE_DISPLAY = {
    "lap": {
        "en": "late arterial phase (primary)",
        "zh": "晚动脉期（主期相）",
    },
    "preartery": {
        "en": "the locally named preartery phase",
        "zh": "本地命名的 preartery 期",
    },
    "pv": {"en": "PV phase", "zh": "PV 期"},
    "delay": {"en": "delayed phase", "zh": "延迟期"},
}


class RJFLLDCEPrimarySa2VADataset(RJFLLSa2VADataset):
    """Joint DCE context with a single LAP grounding target.

    ``manifest_file`` is used only as an audited study whitelist.  Image paths
    are rebuilt from ``image_root`` so the same manifest works when the shared
    dataset is mounted at a different location in a formal training task.
    """

    def __init__(
            self,
            manifest_file: str,
            phases: Sequence[str] = ("lap", "preartery", "pv", "delay"),
            main_phase: str = "lap",
            max_samples: Optional[int] = None,
            **kwargs):
        self.manifest_file = Path(manifest_file).resolve()
        if not self.manifest_file.is_file():
            raise FileNotFoundError(self.manifest_file)

        self.dce_phases = tuple(str(phase).strip() for phase in phases)
        self.main_phase = str(main_phase).strip()
        if not self.dce_phases:
            raise ValueError("phases must not be empty")
        if self.dce_phases[0] != self.main_phase:
            raise ValueError(
                "The primary phase must be the first image. Got "
                f"main_phase={self.main_phase!r}, phases={self.dce_phases!r}"
            )
        unknown = set(self.dce_phases) - set(_PHASE_DISPLAY)
        if unknown:
            raise ValueError(f"Unsupported DCE phases: {sorted(unknown)}")

        with self.manifest_file.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if not rows or "study_id" not in rows[0]:
            raise ValueError(
                f"Manifest has no study_id column or is empty: {self.manifest_file}"
            )
        self.allowed_study_ids = {
            row["study_id"].strip() for row in rows if row["study_id"].strip()
        }
        if not self.allowed_study_ids:
            raise ValueError(f"Manifest contains no studies: {self.manifest_file}")

        cache_dir_value = kwargs.get("index_cache_dir")
        # Let the parent build/load the patient-level split index, but postpone
        # max_samples until after filtering it to audited LAP records.
        super().__init__(max_samples=None, **kwargs)
        if self.image_root is None:
            raise ValueError(
                "RJFLLDCEPrimarySa2VADataset requires image_root so phase paths "
                "can be rebuilt independently of the manifest mount point"
            )

        cache_dir = (
            Path(cache_dir_value).resolve()
            if cache_dir_value else self.annotation_file.parent
        )
        self.offsets = self._build_or_load_primary_offsets(cache_dir)
        self._apply_max_samples(max_samples)
        if len(self.offsets) == 0:
            raise ValueError(
                f"No audited {self.main_phase!r} records in split {self.split!r}"
            )

        print_log(
            "RJ_FLL DCE primary dataset: "
            f"split={self.split}, slices={len(self.offsets)}, "
            f"studies={len(self.allowed_study_ids)}, "
            f"phase_order={self.dce_phases}, main_phase={self.main_phase}"
        )

    def _build_or_load_primary_offsets(self, cache_dir: Path) -> np.ndarray:
        cache_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "version": 1,
            "annotation": _source_fingerprint(self.annotation_file),
            "manifest": _source_fingerprint(self.manifest_file),
            "split": self.split,
            "split_seed": self.split_seed,
            "main_phase": self.main_phase,
            "phases": list(self.dce_phases),
        }
        digest = hashlib.sha256(
            json.dumps(metadata, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        stem = f"dce-primary-{self.split}-{self.main_phase}-{digest}"
        index_path = cache_dir / f"{stem}.offsets.npy"
        meta_path = cache_dir / f"{stem}.meta.json"

        if index_path.is_file() and meta_path.is_file():
            try:
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if cached_meta == metadata:
                    return np.load(index_path, mmap_mode="r")
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        selected = []
        with self.annotation_file.open("rb") as handle:
            for offset in self.offsets:
                handle.seek(int(offset))
                record = json.loads(handle.readline())
                if record.get("phase") != self.main_phase:
                    continue
                if record.get("study_id") not in self.allowed_study_ids:
                    continue
                selected.append(int(offset))

        values = np.asarray(selected, dtype=np.uint64)
        tmp_index = index_path.with_name(
            f"{index_path.name}.{os.getpid()}.tmp.npy"
        )
        tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
        np.save(tmp_index, values, allow_pickle=False)
        tmp_meta.write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(tmp_index, index_path)
        os.replace(tmp_meta, meta_path)
        return np.load(index_path, mmap_mode="r")

    def _apply_max_samples(self, max_samples: Optional[int]) -> None:
        if max_samples is None or int(max_samples) <= 0:
            return
        max_samples = int(max_samples)
        if max_samples >= len(self.offsets):
            return
        subset_seed = self._stable_seed(
            f"{self.split_seed}|{self.split}|dce_primary_subset"
        )
        rng = np.random.default_rng(subset_seed)
        selected = np.sort(
            rng.choice(len(self.offsets), size=max_samples, replace=False)
        )
        self.offsets = np.asarray(self.offsets[selected], dtype=np.uint64)

    def _phase_image_path(self, study_id: str, phase: str) -> Path:
        return self._existing_nifti(
            self.image_root / study_id / f"{phase}.nii.gz"
        )

    @staticmethod
    def _corresponding_z(
            reference_nifti, moving_nifti, reference_z: int) -> int:
        """Map the reference slice centre to the nearest moving-phase slice.

        This uses only NIfTI geometry.  It does not perform intensity-based
        registration, which the pilot audit showed could drift on some phases.
        """
        reference_shape = reference_nifti.shape
        centre_voxel = np.asarray([
            (reference_shape[0] - 1) / 2.0,
            (reference_shape[1] - 1) / 2.0,
            float(reference_z),
            1.0,
        ])
        world_point = reference_nifti.affine @ centre_voxel
        moving_voxel = np.linalg.solve(moving_nifti.affine, world_point)
        moving_z = int(np.rint(moving_voxel[2]))
        return int(np.clip(moving_z, 0, moving_nifti.shape[2] - 1))

    def _load_phase_images(
            self, record: dict, reference_z: int,
            primary_image: Image.Image) -> list[Image.Image]:
        study_id = record["study_id"]
        reference_path = self._phase_image_path(study_id, self.main_phase)
        reference_nifti = nib.load(str(reference_path))
        images = [primary_image]
        resampling = getattr(Image, "Resampling", Image)

        for phase in self.dce_phases[1:]:
            moving_path = self._phase_image_path(study_id, phase)
            moving_nifti = nib.load(str(moving_path))
            moving_z = self._corresponding_z(
                reference_nifti, moving_nifti, reference_z
            )
            moving_slice = np.asarray(
                moving_nifti.dataobj[:, :, moving_z], dtype=np.float32
            )
            moving_slice = np.rot90(moving_slice, k=1)
            image = self._mri_slice_to_pil(moving_slice)
            if image.size != primary_image.size:
                image = image.resize(primary_image.size, resampling.BICUBIC)
            images.append(image)
        return images

    def _multiphase_instruction(self, language: str) -> str:
        descriptions = [_PHASE_DISPLAY[p] for p in self.dce_phases]
        if language == "zh":
            order = "、".join(item["zh"] for item in descriptions)
            return (
                f"下面依次给出四张同一检查的DCE MRI切片：{order}。"
                "请综合辅助期相的信息，但只在第一张晚动脉期图像上完成分割。"
            )
        if language == "mixed":
            order = ", ".join(item["en"] for item in descriptions)
            return (
                f"下面四张 DCE MRI images are ordered as: {order}. "
                "请 use the auxiliary phases as context, but segment only the "
                "first late arterial image."
            )
        order = ", ".join(item["en"] for item in descriptions)
        return (
            f"Four DCE MRI slices from the same study are ordered as: {order}. "
            "Use the auxiliary phases as context, but segment only the first "
            "late arterial image."
        )

    def prepare_data(self, index):
        record = self._read_record(index % self.real_len())
        if record.get("phase") != self.main_phase:
            raise RuntimeError(
                f"DCE index contains non-primary record: {record.get('sample_id')}"
            )

        rng = None
        if self.deterministic_sampling:
            rng = np.random.default_rng(self._stable_seed(
                f"{self.split_seed}|{record['sample_id']}|dce_primary_sample"
            ))

        image_path, mask_path = self._resolve_paths(record)
        image_volume, mask_volume = self._load_volumes(image_path, mask_path)
        z_index = int(record["z_index"])
        if not 0 <= z_index < image_volume.shape[2]:
            raise IndexError(
                f"Invalid z_index={z_index} for {record['sample_id']}"
            )

        image_slice = np.rot90(image_volume[:, :, z_index], k=1)
        mask_slice = np.rot90(mask_volume[:, :, z_index], k=1)
        primary_image = self._mri_slice_to_pil(image_slice)
        images = self._load_phase_images(record, z_index, primary_image)

        masks = []
        conversations = []
        target_label_ids = []
        metric_label_ids_seen = set()
        selected_targets = self._select_targets(record, rng=rng)
        for turn_index, (target, is_group) in enumerate(selected_targets):
            if is_group:
                binary = np.isin(
                    mask_slice, target["member_labels_present"]
                )
            else:
                binary = mask_slice == int(target["label_value"])
            if not binary.any():
                raise ValueError(
                    f"Empty target mask in {record['sample_id']}: {target}"
                )

            language = self._sample_language(rng=rng)
            prompts = self._prompt_candidates(
                target, language, self.main_phase, is_group
            )
            if rng is None:
                prompt = random.choice(prompts)
            else:
                prompt = prompts[int(rng.integers(len(prompts)))]
            if turn_index == 0:
                prompt = (
                    self.begin_str
                    + self._multiphase_instruction(language)
                    + "\n"
                    + prompt
                )
            conversations.append({"from": "human", "value": prompt})
            conversations.append({"from": "gpt", "value": self.answer_template})
            masks.append(torch.from_numpy(binary.astype(np.uint8).copy()))

            label_id = -1 if is_group else int(target["label_value"])
            if label_id in metric_label_ids_seen:
                target_label_ids.append(-1)
            else:
                target_label_ids.append(label_id)
                metric_label_ids_seen.add(label_id)

        out_data = {"masks": torch.stack(masks, dim=0)}
        if self.return_metadata:
            out_data.update(
                target_label_ids=torch.tensor(
                    target_label_ids, dtype=torch.long
                ),
                sample_id=f"{record['sample_id']}_dce4_lap_primary",
                patient_id=record["patient_id"],
            )

        image_data = self._process_multiple_images(images)
        grounding_frames = image_data.get("g_pixel_values")
        if not isinstance(grounding_frames, list) or \
                len(grounding_frames) != len(self.dce_phases):
            raise RuntimeError(
                "Expected one grounding image per DCE phase before selecting "
                f"the LAP frame, got {type(grounding_frames)!r}"
            )
        # Critical design choice: all four images remain in Qwen/Lingshu, while
        # SAM2 receives only frame zero (LAP).  The collator therefore reports
        # frames_per_batch=[1] and the existing validation path remains valid.
        image_data["g_pixel_values"] = grounding_frames[0]

        grid = image_data.get("image_grid_thw")
        if grid is None or int(grid.shape[0]) != len(self.dce_phases):
            raise RuntimeError(
                "Qwen processor did not return one image grid per DCE phase: "
                f"shape={getattr(grid, 'shape', None)}"
            )
        merge_length = self.preprocessor.image_processor.merge_size ** 2
        frame_token_counts = [
            int(row.prod()) // merge_length for row in grid
        ]
        if len(set(frame_token_counts)) != 1:
            raise RuntimeError(
                "All DCE slices must produce the same Qwen token count because "
                "Sa2VA's multi-image token expansion assumes a fixed count per "
                f"frame; got {frame_token_counts}"
            )
        if sum(frame_token_counts) != int(image_data["num_image_tokens"]):
            raise RuntimeError(
                "Qwen image-token accounting mismatch: "
                f"per_frame={frame_token_counts}, "
                f"reported_total={image_data['num_image_tokens']}"
            )

        out_data.update(image_data)
        image_tokens = self._create_token_string(
            image_data["num_image_tokens"], len(images)
        )
        encoded_conversation = self._process_conversations_for_encoding(
            conversations, image_tokens, is_video=True
        )
        if self.arch_type == "qwen" and "num_frame_tokens" in image_data:
            encoded_conversation = self._expand_video_tokens(
                encoded_conversation,
                image_data["num_frame_tokens"],
                image_data["num_image_tokens"],
            )
        token_data = self.get_inputid_labels(encoded_conversation)
        context_token_id = self.tokenizer.convert_tokens_to_ids(
            self.IMG_CONTEXT_TOKEN
        )
        actual_image_tokens = sum(
            int(token_id == context_token_id)
            for token_id in token_data["input_ids"]
        )
        expected_image_tokens = int(image_data["num_image_tokens"])
        if actual_image_tokens != expected_image_tokens:
            raise ValueError(
                "The conversation was truncated before all four DCE images "
                "could be represented. Increase RJ_FLL_MAX_LENGTH. "
                f"expected_image_tokens={expected_image_tokens}, "
                f"actual_image_tokens={actual_image_tokens}, "
                f"sequence_length={len(token_data['input_ids'])}"
            )
        out_data.update(token_data)
        return out_data
