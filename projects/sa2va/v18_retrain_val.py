"""AT1 validation on the current training weights."""

import hashlib

from mmengine.runner import ValLoop
from mmengine.runner.amp import autocast
import torch

from .evaluation.rj_fll_v16_metric import RJFLLV16Metric
from .v18_retrain_masks import predict_sample
from .v18_retrain_plan import SCALES


def unwrap_v18(model):
    while getattr(model, "module", model) is not model:
        model = model.module
    return model


class V18RetrainValLoop(ValLoop):
    def run(self):
        self.forward_calls = 0
        return super().run()

    @torch.no_grad()
    def run_iter(self, idx, data_batch):
        views = data_batch["views"]
        if len(views) != len(SCALES):
            raise ValueError("Expected one reference view and two zoomed views.")
        original_batch = views[0]
        self.runner.call_hook("before_val_iter", batch_idx=idx, data_batch=original_batch)
        model = self.runner.model
        backend = unwrap_v18(model).grounding_encoder
        with autocast(enabled=self.fp16):
            outputs = [predict_sample(model, views, backend)]
        self.forward_calls += len(SCALES)
        self.evaluator.process(data_samples=outputs, data_batch=original_batch)
        self.runner.call_hook("after_val_iter", batch_idx=idx, data_batch=original_batch, outputs=outputs)


class AT1Metric(RJFLLV16Metric):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._fingerprint = hashlib.sha256()
        self.last_fingerprint = None

    def process(self, data_batch, data_samples):
        super().process(data_batch, data_samples)
        for sample in data_samples:
            labels = sample["target_label_ids"].detach().cpu().numpy().astype("<i8")
            truth = (sample["gt_masks"].detach() > 0.5).cpu().numpy().astype("uint8")
            self._fingerprint.update(str(sample["sample_id"]).encode() + b"\0")
            self._fingerprint.update(labels.tobytes())
            self._fingerprint.update(truth.tobytes())

    def evaluate(self, size):
        result = super().evaluate(size)
        self.last_fingerprint = self._fingerprint.hexdigest()
        self._fingerprint = hashlib.sha256()
        return result
