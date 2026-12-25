"""V18 with dense MedSAM3 mask supervision."""

from sam3.train.loss.loss_fns import Masks

from .sa2va_v18_medsam3 import Sa2VAV18MedSAM3
from ..v18_retrain_plan import MASK_DICE_WEIGHT, MASK_FOCAL_WEIGHT


class Sa2VAV18Retrain(Sa2VAV18MedSAM3):
    def __init__(self, *, mask_dice_weight, **kwargs):
        super().__init__(**kwargs)
        (term,) = [loss for loss in self.grounding_encoder.criterion.loss_fns_find
                   if isinstance(loss, Masks)]
        if (term.weight_dict != {"loss_mask": MASK_FOCAL_WEIGHT, "loss_dice": MASK_DICE_WEIGHT}
                or term.focal_alpha != 0.25 or term.focal_gamma != 2.0
                or term.num_sample_points is not None or mask_dice_weight != MASK_DICE_WEIGHT):
            raise ValueError("Unexpected V18 mask loss settings.")
        print(f"V18_RETRAIN_MASK_FOCAL_WEIGHT={MASK_FOCAL_WEIGHT}; "
              f"MASK_DICE_WEIGHT={mask_dice_weight}", flush=True)
