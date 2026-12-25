"""Fixed settings for the V18 Dice-15 retraining run."""

from v18_at1 import SCALES
from v18_at1.labels import ORGAN_IDS

TRAIN_ITERS = 100000
VALIDATION_INTERVAL = 5000
SMOKE_ITERS = 8
PEAK_LR = 4e-5
WARMUP_ITERS = 5000
MIN_LR = 1e-6
MASK_FOCAL_WEIGHT = 200.0
MASK_DICE_WEIGHT = 15.0
LESION_FLOOR = 0.8100

CANVAS = (256, 256)
PIXEL_THRESHOLD = 0.50
NMS_IOU = 0.50
SCORE_THRESHOLDS = (0.50, 0.30, 0.20)
DICE_KEYS = ("organ_macro_dice", "lesion_macro_dice", "balanced_dice")
SUMMARY_NAME = "v18_retrain_summary.csv"
BEST_NAME = "v18_retrain_best.json"
BEST_FILENAMES = {
    "balanced": "best_rjfll_balanced_dice.pth",
    "organ": "best_rjfll_organ_macro_dice.pth",
    "lesion": "best_rjfll_lesion_macro_dice.pth",
}


def checkpoint_rank(kind, row):
    organ = row["organ_macro_dice"]
    lesion = row["lesion_macro_dice"]
    if kind == "organ":
        return lesion >= LESION_FLOOR, organ, lesion
    if kind == "lesion":
        return lesion, organ
    return row["balanced_dice"], lesion, organ


def validation_steps(smoke):
    if smoke:
        return (SMOKE_ITERS,)
    return tuple(range(VALIDATION_INTERVAL, TRAIN_ITERS + 1, VALIDATION_INTERVAL))
