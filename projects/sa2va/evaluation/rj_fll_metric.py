"""Validation metrics for the RJ_FLL text-guided segmentation dataset."""

from collections import defaultdict

from mmengine.evaluator import BaseMetric


from v18_at1.labels import LABELS as _LABELS


class RJFLLSegMetric(BaseMetric):
    """Compute positive-target Dice/IoU without retaining full-size masks.

    ``balanced_dice`` gives the organ macro Dice and lesion macro Dice equal
    weight.  It is therefore suitable for best-checkpoint selection when both
    target families matter, even though organ masks are much more frequent and
    much larger than lesion masks.
    """

    default_prefix = "rjfll"

    def __init__(self, threshold: float = 0.0,
                 collect_device: str = "cpu", prefix=None,
                 collect_dir=None):
        super().__init__(
            collect_device=collect_device,
            prefix=prefix,
            collect_dir=collect_dir,
        )
        self.threshold = float(threshold)

    def process(self, data_batch, data_samples) -> None:
        del data_batch
        for sample in data_samples:
            pred_masks = sample["pred_masks"]
            gt_masks = sample["gt_masks"]
            label_ids = sample["target_label_ids"].reshape(-1)

            if pred_masks.ndim == 4 and pred_masks.shape[1] == 1:
                pred_masks = pred_masks[:, 0]
            if gt_masks.ndim == 4 and gt_masks.shape[1] == 1:
                gt_masks = gt_masks[:, 0]
            if pred_masks.shape != gt_masks.shape:
                raise ValueError(
                    "Prediction/ground-truth shape mismatch in validation: "
                    f"{tuple(pred_masks.shape)} vs {tuple(gt_masks.shape)}"
                )
            if pred_masks.shape[0] != label_ids.numel():
                raise ValueError(
                    "Prediction/label count mismatch in validation: "
                    f"{pred_masks.shape[0]} vs {label_ids.numel()}"
                )

            pred_binary = pred_masks > self.threshold
            gt_binary = gt_masks > 0.5
            reduce_dims = tuple(range(1, pred_binary.ndim))
            intersection = (pred_binary & gt_binary).sum(dim=reduce_dims)
            pred_area = pred_binary.sum(dim=reduce_dims)
            gt_area = gt_binary.sum(dim=reduce_dims)

            # Append one entry per dataset item.  MMEngine truncates distributed
            # results to dataset length, so appending one entry per mask would
            # incorrectly discard four of the five targets from each slice.
            self.results.append(dict(
                label_ids=label_ids.detach().cpu(),
                intersection=intersection.detach().cpu(),
                pred_area=pred_area.detach().cpu(),
                gt_area=gt_area.detach().cpu(),
                seg_token_correct=int(sample.get("seg_token_correct", 0)),
                seg_token_total=int(sample.get("seg_token_total", 0)),
            ))

    def compute_metrics(self, results: list) -> dict:
        eps = 1e-8
        per_label = defaultdict(lambda: dict(
            count=0,
            dice_sum=0.0,
            iou_sum=0.0,
            intersection=0.0,
            pred_area=0.0,
            gt_area=0.0,
            empty_predictions=0,
        ))
        target_count = 0
        dice_sum = 0.0
        iou_sum = 0.0
        total_intersection = 0.0
        total_pred_area = 0.0
        total_gt_area = 0.0
        empty_predictions = 0
        seg_token_correct = 0
        seg_token_total = 0

        for result in results:
            seg_token_correct += int(result.get("seg_token_correct", 0))
            seg_token_total += int(result.get("seg_token_total", 0))
            values = zip(
                result["label_ids"].tolist(),
                result["intersection"].tolist(),
                result["pred_area"].tolist(),
                result["gt_area"].tolist(),
            )
            for label_id, intersection, pred_area, gt_area in values:
                label_id = int(label_id)
                if label_id not in _LABELS:
                    continue
                intersection = float(intersection)
                pred_area = float(pred_area)
                gt_area = float(gt_area)
                union = pred_area + gt_area - intersection
                dice = (2.0 * intersection) / (pred_area + gt_area + eps)
                iou = intersection / (union + eps)

                stats = per_label[label_id]
                stats["count"] += 1
                stats["dice_sum"] += dice
                stats["iou_sum"] += iou
                stats["intersection"] += intersection
                stats["pred_area"] += pred_area
                stats["gt_area"] += gt_area
                stats["empty_predictions"] += int(pred_area == 0)

                target_count += 1
                dice_sum += dice
                iou_sum += iou
                total_intersection += intersection
                total_pred_area += pred_area
                total_gt_area += gt_area
                empty_predictions += int(pred_area == 0)

        if target_count == 0:
            raise RuntimeError(
                "RJFLLSegMetric received no supported label targets")

        label_dice = {}
        label_iou = {}
        for label_id, stats in per_label.items():
            count = stats["count"]
            label_dice[label_id] = stats["dice_sum"] / count
            label_iou[label_id] = stats["iou_sum"] / count

        organ_ids = [
            label_id for label_id, (_, family) in _LABELS.items()
            if family == "organ" and label_id in label_dice
        ]
        lesion_ids = [
            label_id for label_id, (_, family) in _LABELS.items()
            if family == "lesion" and label_id in label_dice
        ]
        if not organ_ids or not lesion_ids:
            raise RuntimeError(
                "Validation subset must contain both organ and lesion targets")

        organ_macro_dice = sum(label_dice[i] for i in organ_ids) / len(organ_ids)
        lesion_macro_dice = sum(label_dice[i] for i in lesion_ids) / len(lesion_ids)
        organ_macro_iou = sum(label_iou[i] for i in organ_ids) / len(organ_ids)
        lesion_macro_iou = sum(label_iou[i] for i in lesion_ids) / len(lesion_ids)
        present_ids = organ_ids + lesion_ids

        metrics = {
            "balanced_dice": (organ_macro_dice + lesion_macro_dice) / 2.0,
            "balanced_iou": (organ_macro_iou + lesion_macro_iou) / 2.0,
            "organ_macro_dice": organ_macro_dice,
            "lesion_macro_dice": lesion_macro_dice,
            "organ_macro_iou": organ_macro_iou,
            "lesion_macro_iou": lesion_macro_iou,
            "macro_dice": sum(label_dice[i] for i in present_ids) / len(present_ids),
            "macro_iou": sum(label_iou[i] for i in present_ids) / len(present_ids),
            "mean_target_dice": dice_sum / target_count,
            "mean_target_iou": iou_sum / target_count,
            "micro_dice": (
                2.0 * total_intersection /
                (total_pred_area + total_gt_area + eps)
            ),
            "micro_iou": (
                total_intersection /
                (total_pred_area + total_gt_area - total_intersection + eps)
            ),
            "empty_prediction_rate": empty_predictions / target_count,
            "seg_token_accuracy": (
                seg_token_correct / seg_token_total
                if seg_token_total else 0.0
            ),
            "seg_token_targets": seg_token_total,
            "samples": len(results),
            "targets": target_count,
            "labels_evaluated": len(present_ids),
        }

        for label_id in sorted(label_dice):
            name, _ = _LABELS[label_id]
            key = f"{label_id:02d}_{name}"
            stats = per_label[label_id]
            metrics[f"dice/{key}"] = label_dice[label_id]
            metrics[f"iou/{key}"] = label_iou[label_id]
            metrics[f"count/{key}"] = stats["count"]
            metrics[f"empty_rate/{key}"] = (
                stats["empty_predictions"] / stats["count"]
            )

        return metrics
