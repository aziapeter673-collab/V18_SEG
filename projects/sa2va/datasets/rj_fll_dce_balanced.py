"""Lesion-balanced replay for the four-phase LAP-primary DCE dataset.

This module deliberately changes only the training sampler.  The image inputs,
model, losses, target count per sample, validation set and evaluation metric are
identical to ``RJFLLDCEPrimarySa2VADataset``.

Every natural LAP record is retained once.  For training only, lesion-positive
records are replayed until all active lesion classes have the same positive-slice exposure
as the most frequent lesion.  A replay record carries its intended label into
``_select_targets`` so that the replayed lesion is guaranteed to be one of the
five supervised masks, rather than merely being present in the source mask.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np
from mmengine import print_log

from .rj_fll_dce import RJFLLDCEPrimarySa2VADataset


from v18_at1.labels import LESION_IDS as _DEFAULT_LESION_LABELS
_FORCED_LABEL_KEY = "_rjfll_forced_target_label"


class RJFLLDCEBalancedSa2VADataset(RJFLLDCEPrimarySa2VADataset):
    """DCE-primary dataset with deterministic lesion-balanced replay.

    ``max_samples`` is intentionally applied *after* replay construction.  A
    small smoke-test subset therefore exercises the replay path, whereas a
    value of ``None`` or ``0`` uses the complete balanced training epoch.
    Validation and test splits never receive replay samples.
    """

    def __init__(
            self,
            balance_lesions: bool = True,
            balance_labels: Sequence[int] = _DEFAULT_LESION_LABELS,
            target_epoch_samples: Optional[int] = None,
            priority_labels: Sequence[int] = (20, 21),
            priority_weight: float = 2.0,
            balance_seed_offset: int = 9173,
            max_samples: Optional[int] = None,
            **kwargs):
        self.balance_lesions = bool(balance_lesions)
        self.balance_labels = tuple(int(value) for value in balance_labels)
        if not self.balance_labels:
            raise ValueError("balance_labels must not be empty")
        if len(set(self.balance_labels)) != len(self.balance_labels):
            raise ValueError(
                f"balance_labels contains duplicates: {self.balance_labels}"
            )
        self.priority_labels = tuple(int(value) for value in priority_labels)
        unknown_priority = set(self.priority_labels) - set(self.balance_labels)
        if unknown_priority:
            raise ValueError(
                "priority_labels must be a subset of balance_labels; got "
                f"{sorted(unknown_priority)}"
            )
        self.priority_weight = float(priority_weight)
        if self.priority_weight <= 0:
            raise ValueError("priority_weight must be positive")
        self.target_epoch_samples = (
            None if target_epoch_samples is None
            else int(target_epoch_samples)
        )
        self.balance_seed_offset = int(balance_seed_offset)

        # The parent first creates the complete audited LAP split.  We postpone
        # max_samples until after replay has been appended.
        super().__init__(max_samples=None, **kwargs)

        natural_offsets = np.asarray(self.offsets, dtype=np.uint64)
        self.full_natural_sample_count = int(natural_offsets.size)
        forced_labels = np.full(
            natural_offsets.size, -1, dtype=np.int16
        )

        positive_counts = {label: 0 for label in self.balance_labels}
        replay_counts = {label: 0 for label in self.balance_labels}
        target_exposures = {label: 0 for label in self.balance_labels}
        target_count = 0

        if self.split == "train" and self.balance_lesions:
            pools = self._collect_positive_offset_pools(natural_offsets)
            positive_counts = {
                label: len(pools[label]) for label in self.balance_labels
            }
            missing = [
                label for label, values in pools.items() if not values
            ]
            if missing:
                raise ValueError(
                    "Cannot balance lesion labels with no positive training "
                    f"slices: {missing}"
                )

            target_count = max(positive_counts.values())
            equalization_deficits = {
                label: int(target_count - positive_counts[label])
                for label in self.balance_labels
            }
            minimum_balanced_samples = (
                self.full_natural_sample_count
                + sum(equalization_deficits.values())
            )
            requested_samples = (
                minimum_balanced_samples
                if self.target_epoch_samples is None
                or self.target_epoch_samples <= 0
                else self.target_epoch_samples
            )
            if requested_samples < minimum_balanced_samples:
                raise ValueError(
                    "target_epoch_samples is too small to equalize all lesion "
                    f"classes: requested={requested_samples}, "
                    f"minimum={minimum_balanced_samples}"
                )

            extra_budget = requested_samples - minimum_balanced_samples
            weights = {
                label: (
                    self.priority_weight
                    if label in self.priority_labels else 1.0
                )
                for label in self.balance_labels
            }
            total_weight = sum(weights.values())
            extra_by_label = {
                label: int(extra_budget * weights[label] / total_weight)
                for label in self.balance_labels
            }
            leftover = extra_budget - sum(extra_by_label.values())
            # Give integer-rounding leftovers to priority classes first.
            allocation_order = [
                *[label for label in self.balance_labels
                  if label in self.priority_labels],
                *[label for label in self.balance_labels
                  if label not in self.priority_labels],
            ]
            for index in range(leftover):
                extra_by_label[allocation_order[index % len(allocation_order)]] += 1

            replay_counts = {
                label: equalization_deficits[label] + extra_by_label[label]
                for label in self.balance_labels
            }
            target_exposures = {
                label: positive_counts[label] + replay_counts[label]
                for label in self.balance_labels
            }
            replay_offsets = []
            replay_forced_labels = []
            rng = np.random.default_rng(self._stable_seed(
                f"{self.split_seed}|{self.balance_seed_offset}|"
                "dce_lesion_balanced_replay"
            ))

            for label in self.balance_labels:
                pool = np.asarray(pools[label], dtype=np.uint64)
                replay_count = int(replay_counts[label])
                if replay_count <= 0:
                    continue
                sampled = rng.choice(
                    pool,
                    size=replay_count,
                    replace=replay_count > pool.size,
                ).astype(np.uint64, copy=False)
                replay_offsets.append(sampled)
                replay_forced_labels.append(
                    np.full(replay_count, label, dtype=np.int16)
                )

            if replay_offsets:
                self.offsets = np.concatenate(
                    [natural_offsets, *replay_offsets]
                ).astype(np.uint64, copy=False)
                self.forced_target_labels = np.concatenate(
                    [forced_labels, *replay_forced_labels]
                ).astype(np.int16, copy=False)
            else:
                self.offsets = natural_offsets
                self.forced_target_labels = forced_labels
        else:
            self.offsets = natural_offsets
            self.forced_target_labels = forced_labels

        self.full_replay_sample_count = int(
            np.count_nonzero(self.forced_target_labels >= 0)
        )
        self.full_balanced_sample_count = int(self.offsets.size)
        self.balance_report = {
            "enabled": bool(
                self.split == "train" and self.balance_lesions
            ),
            "labels": list(self.balance_labels),
            "natural_samples": self.full_natural_sample_count,
            "positive_slices": positive_counts,
            "equalization_target_positive_slices": int(target_count),
            "priority_labels": list(self.priority_labels),
            "priority_weight": self.priority_weight,
            "target_exposures_by_label": target_exposures,
            "replay_samples_by_label": replay_counts,
            "replay_samples": self.full_replay_sample_count,
            "balanced_samples": self.full_balanced_sample_count,
        }

        self._apply_balanced_max_samples(max_samples)
        # The parent/base dataset creates this lazily.  Reset it explicitly in
        # case future Sa2VA versions initialise it earlier.
        self._index_mapping = None

        print_log(
            "RJ_FLL DCE lesion-balanced dataset: "
            f"split={self.split}, natural={self.full_natural_sample_count}, "
            f"replay={self.full_replay_sample_count}, "
            f"full={self.full_balanced_sample_count}, active={len(self.offsets)}, "
            f"positive_counts={positive_counts}, replay_counts={replay_counts}"
        )

    def _collect_positive_offset_pools(
            self, offsets: np.ndarray) -> dict[int, list[int]]:
        pools: dict[int, list[int]] = defaultdict(list)
        wanted = set(self.balance_labels)
        with self.annotation_file.open("rb") as handle:
            for offset in offsets:
                handle.seek(int(offset))
                record = json.loads(handle.readline())
                present = {
                    int(target.get("label_value", -1))
                    for target in record.get("targets", [])
                }
                for label in wanted.intersection(present):
                    pools[label].append(int(offset))
        return {label: pools[label] for label in self.balance_labels}

    def _apply_balanced_max_samples(
            self, max_samples: Optional[int]) -> None:
        if max_samples is None or int(max_samples) <= 0:
            return
        max_samples = int(max_samples)
        if max_samples >= len(self.offsets):
            return

        if self.split != "train":
            # Preserve the parent DCE dataset's exact validation/test subset.
            subset_seed = self._stable_seed(
                f"{self.split_seed}|{self.split}|dce_primary_subset"
            )
            rng = np.random.default_rng(subset_seed)
            chosen = np.sort(rng.choice(
                len(self.offsets), size=max_samples, replace=False
            ))
            self.offsets = np.asarray(
                self.offsets[chosen], dtype=np.uint64
            )
            self.forced_target_labels = np.asarray(
                self.forced_target_labels[chosen], dtype=np.int16
            )
            return

        subset_seed = self._stable_seed(
            f"{self.split_seed}|{self.balance_seed_offset}|{self.split}|"
            "dce_lesion_balanced_subset"
        )
        rng = np.random.default_rng(subset_seed)
        selected: list[int] = []

        # For smoke tests, include one replay entry for as many labels as fit.
        # Formal training uses max_samples=0 and therefore never enters here.
        for label in self.balance_labels:
            candidates = np.flatnonzero(
                self.forced_target_labels == label
            )
            if candidates.size and len(selected) < max_samples:
                selected.append(int(rng.choice(candidates)))

        remaining = max_samples - len(selected)
        if remaining > 0:
            available = np.setdiff1d(
                np.arange(len(self.offsets), dtype=np.int64),
                np.asarray(selected, dtype=np.int64),
                assume_unique=False,
            )
            selected.extend(
                int(value) for value in rng.choice(
                    available, size=remaining, replace=False
                )
            )

        chosen = np.asarray(selected, dtype=np.int64)
        # Shuffle after the mandatory per-label entries are chosen so a smoke
        # run does not always process lesions in numeric label order.
        rng.shuffle(chosen)
        self.offsets = np.asarray(
            self.offsets[chosen], dtype=np.uint64
        )
        self.forced_target_labels = np.asarray(
            self.forced_target_labels[chosen], dtype=np.int16
        )

    def _read_record(self, index: int) -> dict:
        record = super()._read_record(index)
        forced_label = int(self.forced_target_labels[index])
        if forced_label >= 0:
            # Each json.loads call returns a fresh dict, so this never mutates
            # the on-disk annotation or leaks into another sample.
            record[_FORCED_LABEL_KEY] = forced_label
        return record

    def _select_targets(self, record: dict, rng=None):
        selected = super()._select_targets(record, rng=rng)
        forced_label = int(record.get(_FORCED_LABEL_KEY, -1))
        if forced_label < 0:
            return selected

        if any(
                not is_group and int(target["label_value"]) == forced_label
                for target, is_group in selected):
            return selected

        forced_target = next(
            (
                target for target in record.get("targets", [])
                if int(target.get("label_value", -1)) == forced_label
            ),
            None,
        )
        if forced_target is None:
            raise RuntimeError(
                f"Replay label {forced_label} is absent from "
                f"{record.get('sample_id')}"
            )

        # Prefer replacing a non-lesion/group target.  If all five selections
        # are lesions, replace the last one.  The list length remains unchanged.
        replace_index = len(selected) - 1
        lesion_set = set(self.balance_labels)
        for position in range(len(selected) - 1, -1, -1):
            target, is_group = selected[position]
            label = int(target.get("label_value", -1))
            if is_group or label not in lesion_set:
                replace_index = position
                break
        selected[replace_index] = (forced_target, False)
        return selected
