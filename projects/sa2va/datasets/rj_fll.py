"""RJ_FLL axial MRI segmentation dataset for Sa2VA.

The source annotations deliberately keep multilingual prompt banks.  Language
selection happens here at sample time so a training recipe can change the
English/Chinese/code-switched ratio without rewriting annotations.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Literal, Optional

import nibabel as nib
import numpy as np
import torch
from mmengine import print_log
from nibabel.orientations import (apply_orientation, io_orientation,
                                  ornt_transform)
from PIL import Image

from .base import Sa2VABaseDataset


_PATIENT_PATTERN = re.compile(rb'"patient_id"\s*:\s*"([^"]+)"')
_HAN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_PATTERN = re.compile(r"[A-Za-z]")
from v18_at1.labels import LESION_IDS as _LESION_LABELS
_INDEX_VERSION = 1
_PHASE_DESCRIPTIONS = {
    "delay": {"en": "delayed contrast-enhanced", "zh": "延迟期增强"},
    "ip": {"en": "in-phase T1-weighted", "zh": "同相位T1"},
    "lap": {
        "en": "late arterial-phase contrast-enhanced", "zh": "晚动脉期增强"
    },
    "op": {"en": "opposed-phase T1-weighted", "zh": "反相位T1"},
    "preartery": {
        "en": "the locally named preartery", "zh": "preartery"
    },
    "pv": {
        "en": "PV phase contrast-enhanced", "zh": "PV 期增强"
    },
    "t2": {"en": "T2-weighted", "zh": "T2加权"},
}


def _normalise_weights(weights: Dict[str, float]) -> Dict[str, float]:
    expected = {"en", "zh", "mixed"}
    unknown = set(weights) - expected
    if unknown:
        raise ValueError(f"Unknown language weight keys: {sorted(unknown)}")
    values = {key: float(weights.get(key, 0.0)) for key in expected}
    if any(value < 0 for value in values.values()):
        raise ValueError(f"Language weights must be non-negative: {values}")
    total = sum(values.values())
    if total <= 0:
        raise ValueError("At least one language weight must be positive")
    return {key: value / total for key, value in values.items()}


def _language_of_text(text: str) -> str:
    has_han = _HAN_PATTERN.search(text) is not None
    has_latin = _LATIN_PATTERN.search(text) is not None
    if has_han and has_latin:
        return "mixed"
    if has_han:
        return "zh"
    return "en"


def _language_of_category(category: str) -> Optional[str]:
    if category.startswith("en_"):
        return "en"
    if category.startswith("zh_"):
        return "zh"
    if "mixed" in category:
        return "mixed"
    return None


def _patient_split(patient_id: str, ratios: tuple[float, float, float],
                   seed: int) -> str:
    digest = hashlib.sha256(f"{seed}|{patient_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64)
    train_ratio, val_ratio, _ = ratios
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def _source_fingerprint(path: Path) -> dict:
    size = path.stat().st_size
    block = 1024 * 1024
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(block))
        if size > block:
            handle.seek(max(0, size - block))
            digest.update(handle.read(block))
    return {"size": size, "edge_sha256": digest.hexdigest()}


def _index_paths(annotation_file: Path, split: str,
                 ratios: tuple[float, float, float], seed: int,
                 cache_dir: Optional[Path]) -> tuple[Path, Path, Path]:
    cache_dir = cache_dir or annotation_file.parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    ratio_tag = "-".join(str(int(round(value * 10_000))) for value in ratios)
    stem = f"{annotation_file.name}.rjfll-{split}-s{seed}-r{ratio_tag}"
    return (
        cache_dir / f"{stem}.offsets.npy",
        cache_dir / f"{stem}.meta.json",
        cache_dir / f"{stem}.lock",
    )


def build_or_load_offset_index(
        annotation_file: Path,
        split: Literal["train", "val", "test", "all"],
        ratios: tuple[float, float, float],
        seed: int,
        cache_dir: Optional[Path] = None) -> np.ndarray:
    """Return memory-mapped byte offsets, building one shared index if needed."""
    annotation_file = annotation_file.resolve()
    index_path, meta_path, lock_path = _index_paths(
        annotation_file, split, ratios, seed, cache_dir
    )
    fingerprint = _source_fingerprint(annotation_file)
    expected_meta = {
        "index_version": _INDEX_VERSION,
        "annotation_file": annotation_file.name,
        "source": fingerprint,
        "split": split,
        "split_ratios": list(ratios),
        "split_seed": seed,
    }

    def valid_cache() -> bool:
        if not index_path.is_file() or not meta_path.is_file():
            return False
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            return all(metadata.get(key) == value
                       for key, value in expected_meta.items())
        except (OSError, ValueError, json.JSONDecodeError):
            return False

    if valid_cache():
        return np.load(index_path, mmap_mode="r")

    acquired = False
    deadline = time.monotonic() + 900
    while not acquired:
        try:
            descriptor = os.open(
                lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
            os.close(descriptor)
            acquired = True
        except FileExistsError:
            if valid_cache():
                return np.load(index_path, mmap_mode="r")
            try:
                if time.time() - lock_path.stat().st_mtime > 1800:
                    lock_path.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {lock_path}")
            time.sleep(1)

    try:
        if valid_cache():
            return np.load(index_path, mmap_mode="r")
        offsets = []
        next_progress = 50_000
        with annotation_file.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                match = _PATIENT_PATTERN.search(line)
                if match is None:
                    raise ValueError(
                        f"Missing patient_id near byte offset {offset}"
                    )
                patient_id = match.group(1).decode("utf-8")
                if split == "all" or _patient_split(
                        patient_id, ratios, seed) == split:
                    offsets.append(offset)
                if len(offsets) >= next_progress:
                    print_log(
                        f"RJ_FLL index: retained {len(offsets)} {split} slices"
                    )
                    next_progress += 50_000
        values = np.asarray(offsets, dtype=np.uint64)
        tmp_index = index_path.with_name(index_path.name + ".tmp.npy")
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
        np.save(tmp_index, values, allow_pickle=False)
        metadata = {**expected_meta, "records": int(values.size)}
        tmp_meta.write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        os.replace(tmp_index, index_path)
        os.replace(tmp_meta, meta_path)
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
    return np.load(index_path, mmap_mode="r")


class RJFLLSa2VADataset(Sa2VABaseDataset):
    """Language-balanced referring segmentation over axial RJ_FLL slices."""

    def __init__(
            self,
            annotations_dir: str,
            tokenizer,
            prompt_template,
            special_tokens=None,
            extra_image_processor=None,
            preprocessor=None,
            image_root: Optional[str] = None,
            mask_root: Optional[str] = None,
            ann_file: str = "slice_annotations.jsonl",
            ontology_file: str = "label_ontology.json",
            split: Literal["train", "val", "test", "all"] = "train",
            split_ratios=(0.8, 0.1, 0.1),
            split_seed: int = 20260928,
            language_weights=None,
            num_classes_per_sample: int = 5,
            lesion_sampling_weight: float = 5.0,
            include_union_targets: bool = False,
            answer_template: str = "[SEG].",
            volume_cache_size: int = 1,
            index_cache_dir: Optional[str] = None,
            max_samples: Optional[int] = None,
            deterministic_sampling: bool = False,
            return_metadata: bool = False,
            max_length: int = 2048,
            single_image_mode: bool = False,
            arch_type: Literal["intern_vl", "qwen"] = "qwen",
            repeats: float = 1.0,
            name: str = "RJ_FLL_mpMRI",
            **kwargs):
        del kwargs
        self.annotations_dir = Path(annotations_dir).resolve()
        self.annotation_file = self.annotations_dir / ann_file
        self.ontology_file = self.annotations_dir / ontology_file
        if not self.annotation_file.is_file():
            raise FileNotFoundError(self.annotation_file)
        if not self.ontology_file.is_file():
            raise FileNotFoundError(self.ontology_file)
        if split not in {"train", "val", "test", "all"}:
            raise ValueError(f"Unsupported RJ_FLL split: {split}")
        ratios = tuple(float(value) for value in split_ratios)
        if len(ratios) != 3 or any(value < 0 for value in ratios):
            raise ValueError(f"Invalid split ratios: {ratios}")
        ratio_sum = sum(ratios)
        if ratio_sum <= 0:
            raise ValueError("Split ratios sum to zero")
        self.split_ratios = tuple(value / ratio_sum for value in ratios)
        self.split = split
        self.split_seed = int(split_seed)
        self.language_weights = _normalise_weights(
            language_weights or {"en": 1.0, "zh": 0.0, "mixed": 0.0}
        )
        self.num_classes_per_sample = int(num_classes_per_sample)
        if self.num_classes_per_sample <= 0:
            raise ValueError("num_classes_per_sample must be positive")
        self.lesion_sampling_weight = float(lesion_sampling_weight)
        if self.lesion_sampling_weight <= 0:
            raise ValueError("lesion_sampling_weight must be positive")
        self.include_union_targets = bool(include_union_targets)
        if "[SEG]" not in answer_template:
            raise ValueError("answer_template must contain [SEG]")
        self.answer_template = answer_template
        self.volume_cache_size = max(int(volume_cache_size), 0)
        self.deterministic_sampling = bool(deterministic_sampling)
        self.return_metadata = bool(return_metadata)
        self.image_root = Path(image_root).resolve() if image_root else None
        self.mask_root = Path(mask_root).resolve() if mask_root else None
        self.single_image_mode = single_image_mode
        self.begin_str = "<image>\n"
        self.ontology = json.loads(
            self.ontology_file.read_text(encoding="utf-8")
        )
        cache_dir = Path(index_cache_dir).resolve() if index_cache_dir else None
        self.offsets = build_or_load_offset_index(
            self.annotation_file, split, self.split_ratios,
            self.split_seed, cache_dir,
        )
        if max_samples is not None and int(max_samples) > 0:
            max_samples = int(max_samples)
            if max_samples < len(self.offsets):
                subset_seed = self._stable_seed(
                    f"{self.split_seed}|{self.split}|validation_subset"
                )
                subset_rng = np.random.default_rng(subset_seed)
                selected = np.sort(subset_rng.choice(
                    len(self.offsets), size=max_samples, replace=False
                ))
                self.offsets = np.asarray(
                    self.offsets[selected], dtype=np.uint64
                )
        if len(self.offsets) == 0:
            raise ValueError(f"No RJ_FLL records in split {split!r}")
        self._annotation_handle = None
        self._volume_cache = OrderedDict()

        super().__init__(
            tokenizer=tokenizer,
            prompt_template=prompt_template,
            max_length=max_length,
            special_tokens=special_tokens,
            arch_type=arch_type,
            preprocessor=preprocessor,
            extra_image_processor=extra_image_processor,
            repeats=repeats,
            name=name,
        )
        print_log(
            f"RJ_FLL split={split}, slices={len(self.offsets)}, "
            f"language_weights={self.language_weights}, "
            f"deterministic_sampling={self.deterministic_sampling}"
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_annotation_handle"] = None
        state["_volume_cache"] = OrderedDict()
        return state

    def __del__(self):
        handle = getattr(self, "_annotation_handle", None)
        if handle is not None:
            handle.close()

    def real_len(self):
        return len(self.offsets)

    @staticmethod
    def _stable_seed(value: str) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big", signed=False)

    def _get_index_mapping(self):
        """Keep validation indices identical on every distributed rank."""
        if not self.deterministic_sampling:
            return super()._get_index_mapping()
        if self.repeats != 1.0:
            raise ValueError(
                "deterministic_sampling requires repeats=1.0 so validation "
                "contains every selected record exactly once"
            )
        if self._index_mapping is None:
            self._index_mapping = np.arange(self.real_len(), dtype=np.int64)
        return self._index_mapping

    @property
    def modality_length(self):
        return [100] * len(self)

    def _read_record(self, index: int) -> dict:
        if self._annotation_handle is None:
            self._annotation_handle = self.annotation_file.open("rb")
        self._annotation_handle.seek(int(self.offsets[index]))
        return json.loads(self._annotation_handle.readline())

    @staticmethod
    def _existing_nifti(path: Path) -> Path:
        if path.is_file():
            return path
        if path.name.endswith(".nii.gz"):
            alternate = path.with_suffix("")
            if alternate.is_file():
                return alternate
        raise FileNotFoundError(path)

    def _resolve_paths(self, record: dict) -> tuple[Path, Path]:
        if self.image_root is None:
            image_path = Path(record["image_volume"])
        else:
            image_path = (
                self.image_root / record["study_id"] /
                f"{record['phase']}.nii.gz"
            )
        if self.mask_root is None:
            mask_path = Path(record["mask_volume"])
        else:
            mask_path = (
                self.mask_root / record["patient_id"] /
                f"{record['phase']}_mask.nii.gz"
            )
        return self._existing_nifti(image_path), self._existing_nifti(mask_path)

    def _load_volumes(self, image_path: Path,
                      mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
        key = (str(image_path), str(mask_path))
        if key in self._volume_cache:
            image, mask = self._volume_cache.pop(key)
            self._volume_cache[key] = (image, mask)
            return image, mask

        image_nifti = nib.load(str(image_path))
        mask_nifti = nib.load(str(mask_path))
        image = np.asarray(image_nifti.dataobj, dtype=np.float32)
        raw_mask = np.asanyarray(mask_nifti.dataobj)
        if not np.isfinite(raw_mask).all():
            raise ValueError(f"Non-finite mask values: {mask_path}")
        rounded = np.rint(raw_mask)
        if not np.allclose(raw_mask, rounded, atol=1e-5):
            raise ValueError(f"Non-integer mask values: {mask_path}")
        transform = ornt_transform(
            io_orientation(mask_nifti.affine), io_orientation(image_nifti.affine)
        )
        mask = apply_orientation(rounded.astype(np.int16), transform)
        if image.shape != mask.shape:
            raise ValueError(
                f"Image/mask shape mismatch: {image.shape} vs {mask.shape}"
            )
        if self.volume_cache_size:
            self._volume_cache[key] = (image, mask)
            while len(self._volume_cache) > self.volume_cache_size:
                self._volume_cache.popitem(last=False)
        return image, mask

    @staticmethod
    def _mri_slice_to_pil(image_slice: np.ndarray) -> Image.Image:
        image_slice = np.asarray(image_slice, dtype=np.float32)
        finite = np.isfinite(image_slice)
        foreground = finite & (image_slice != 0)
        values = image_slice[foreground]
        if values.size < 16:
            values = image_slice[finite]
        if values.size:
            low, high = np.percentile(values, [1, 99])
        else:
            low, high = 0.0, 1.0
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = 0.0, 1.0
        normalised = np.clip((image_slice - low) / (high - low), 0.0, 1.0)
        normalised[~finite] = 0.0
        pixels = np.rint(normalised * 255.0).astype(np.uint8)
        return Image.fromarray(pixels, mode="L").convert("RGB")

    def _sample_language(self, rng=None) -> str:
        languages = ("en", "zh", "mixed")
        weights = [self.language_weights[key] for key in languages]
        if rng is not None:
            return str(rng.choice(languages, p=weights))
        return random.choices(
            languages,
            weights=weights,
            k=1,
        )[0]

    def _prompt_candidates(self, target: dict, language: str,
                           phase: str, is_group: bool) -> list[str]:
        if is_group:
            entry = self.ontology["hierarchical_union_groups"][target["group_id"]]
        else:
            entry = self.ontology["labels"][str(target["label_value"])]
        candidates = []
        for category, prompts in entry.get("prompt_bank", {}).items():
            if _language_of_category(category) == language:
                candidates.extend(prompts)
        for prompt in target.get("dynamic_location_prompts", []):
            if _language_of_text(prompt) == language:
                candidates.append(prompt)
        current = target.get("selected_training_prompt", "")
        if current and _language_of_text(current) == language:
            candidates.append(current)

        canonical_en = entry["canonical_en"]
        canonical_zh = entry.get("canonical_zh", canonical_en)
        phase_description = _PHASE_DESCRIPTIONS.get(
            phase, {"en": phase, "zh": phase}
        )
        if language == "en":
            candidates.append(
                f"Segment the {canonical_en} on this "
                f"{phase_description['en']} MRI slice."
            )
        elif language == "zh":
            candidates.append(
                f"请在这张{phase_description['zh']}MRI切片中分割"
                f"{canonical_zh}。"
            )
        else:
            candidates.append(
                f"请 segment the {canonical_en} on this "
                f"{phase_description['en']} MRI slice."
            )
        return list(dict.fromkeys(text.strip() for text in candidates if text.strip()))

    def _select_targets(self, record: dict,
                        rng=None) -> list[tuple[dict, bool]]:
        candidates = [(target, False) for target in record["targets"]]
        if self.include_union_targets:
            candidates.extend(
                (target, True)
                for target in record.get("hierarchical_union_targets", [])
            )
        if not candidates:
            raise ValueError(f"No targets in {record['sample_id']}")
        weights = np.asarray([
            self.lesion_sampling_weight
            if (not is_group and target["label_value"] in _LESION_LABELS)
            else 1.0
            for target, is_group in candidates
        ], dtype=np.float64)
        weights /= weights.sum()
        replace = len(candidates) < self.num_classes_per_sample
        chooser = rng if rng is not None else np.random
        indices = chooser.choice(
            len(candidates), self.num_classes_per_sample,
            replace=replace, p=weights,
        )
        return [candidates[int(index)] for index in indices]

    def prepare_data(self, index):
        record = self._read_record(index % self.real_len())
        rng = None
        if self.deterministic_sampling:
            rng = np.random.default_rng(self._stable_seed(
                f"{self.split_seed}|{record['sample_id']}|sample"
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
        image = self._mri_slice_to_pil(image_slice)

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
                target, language, record["phase"], is_group
            )
            if rng is None:
                prompt = random.choice(prompts)
            else:
                prompt = prompts[int(rng.integers(len(prompts)))]
            if turn_index == 0:
                prompt = self.begin_str + prompt
            conversations.append({"from": "human", "value": prompt})
            conversations.append({"from": "gpt", "value": self.answer_template})
            masks.append(torch.from_numpy(binary.astype(np.uint8).copy()))
            label_id = -1 if is_group else int(target["label_value"])
            # Slices with fewer targets than ``num_classes_per_sample`` are
            # padded by sampling with replacement for model compatibility.
            # Mark repeated labels as metric padding so validation does not
            # count the same slice/label pair multiple times.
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
                sample_id=record["sample_id"],
                patient_id=record["patient_id"],
            )
        image_data = self._process_single_image(image, self.single_image_mode)
        out_data.update(image_data)
        image_tokens = self._create_image_token_string(
            image_data["num_image_tokens"]
        )
        encoded_conversation = self._process_conversations_for_encoding(
            conversations, image_tokens
        )
        out_data.update(self.get_inputid_labels(encoded_conversation))
        return out_data
