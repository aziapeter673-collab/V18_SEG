"""Score the standard masks and track zero-overlap targets for each lesion class."""

from .rj_fll_metric import RJFLLSegMetric, _LABELS
from ..v16_protocol import ACTIVE_LABELS, LESION_IDS


class RJFLLV16Metric(RJFLLSegMetric):
    def __init__(self, require_all_labels=True, **kwargs):
        super().__init__(**kwargs)
        self.require_all_labels = require_all_labels

    def compute_metrics(self, results):
        found = set()
        totals = dict.fromkeys(LESION_IDS, 0)
        missed = dict.fromkeys(LESION_IDS, 0)
        for result in results:
            for label, intersection, area in zip(result["label_ids"].tolist(), result["intersection"].tolist(),
                                                 result["gt_area"].tolist()):
                if label == -1:  # Ignore repeated text requests for the same target.
                    continue
                if label not in ACTIVE_LABELS:
                    raise ValueError(f"Unexpected V16 evaluation label: {label}")
                found.add(label)
                if label in totals and area > 0:
                    totals[label] += 1
                    missed[label] += int(intersection == 0)
        if self.require_all_labels and found != ACTIVE_LABELS:
            raise ValueError(f"V16 validation is missing classes {sorted(ACTIVE_LABELS - found)}")
        metrics = super().compute_metrics(results)
        for label, count in totals.items():
            if count:
                metrics[f"zero_overlap_rate/{label:02d}_{_LABELS[label][0]}"] = missed[label] / count
        return metrics
