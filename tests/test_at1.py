"""Offline tests use only synthetic tensors and published scalar metrics."""
import csv
import sys
import unittest
from pathlib import Path
from statistics import mean

import torch
from v18_at1 import fuse_at1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "at1"))
from weights import load_weights
from v18_at1.labels import ACTIVE_LABELS, ORGAN_IDS, LESION_IDS, eligible_targets
from projects.sa2va.v18_retrain_plan import BEST_FILENAMES as FILENAMES


class TestAT1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_label_routing_and_threshold(self):
        ids = [*sorted(ORGAN_IDS), *LESION_IDS, -1]
        original = torch.zeros(len(ids), 256, 256, dtype=torch.bool)
        original[10:, 2:9, 1:55] = True
        def view(p):
            return torch.full((len(ids), 2, 3), p), torch.ones(2, 3, dtype=torch.bool)
        out = fuse_at1([view(.1), view(.4), view(.9)], original, ids)
        for j, label in enumerate(ids[:10]):
            self.assertTrue((out[j] == (label in (4, 11))).all())
        self.assertTrue(torch.equal(out[10:], original[10:]))
        self.assertFalse(fuse_at1([view(.5)] * 3, original, ids)[:10].any())

    def test_coverage_normalization(self):
        mask = torch.zeros(2, 256, 256, dtype=torch.bool)
        valid = torch.ones(3, 4, dtype=torch.bool)
        partial = valid.clone()
        partial[:, :2] = False
        views = [(torch.full((2, 3, 4), .8), valid),
                 (torch.zeros(2, 3, 4), partial), (torch.zeros(2, 3, 4), partial)]
        result = fuse_at1(views, mask, [1, 11])
        self.assertTrue(result[:, :, :128].all())
        self.assertFalse(result[:, :, 128:].any())
        with self.assertRaises(ValueError):
            fuse_at1(views[::-1], mask, [1, 11])
        with self.assertRaises(ValueError):
            fuse_at1(views[:2], mask, [1, 11])

    def test_checkpoint_contract(self):
        import tempfile
        model = torch.nn.Linear(2, 3)
        meta = dict(kind="organ", iteration=95000, policy="AT1", label_ids=sorted(ACTIVE_LABELS),
                    filename=FILENAMES["organ"], tensors=2)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "fixture.pth"
            def save():
                torch.save(dict(meta=meta, state_dict=model.state_dict()), f)
            save()
            load_weights(model, f)
            meta["label_ids"] = [1]
            save()
            with self.assertRaises(ValueError):
                load_weights(model, f)
            meta["label_ids"] = sorted(ACTIVE_LABELS)
            meta["tensors"] = 7
            save()
            with self.assertRaises(ValueError):
                load_weights(model, f)

    def test_label_scope(self):
        self.assertEqual((len(ORGAN_IDS), len(LESION_IDS)), (10, 5))
        record = {"targets": [{"label_value": i} for i in range(1, 30)]}
        self.assertEqual({t["label_value"] for t in eligible_targets(record)}, ACTIVE_LABELS)
        with self.assertRaises(ValueError):
            fuse_at1([], torch.empty(0), [99])

    def test_published_scores(self):
        with (ROOT / "results/at1_per_label.csv").open() as f:
            labels = {int(r["label"][:2]): float(r["dice"]) for r in csv.DictReader(f)}
        self.assertEqual(set(labels), ACTIVE_LABELS)
        with (ROOT / "results/validation.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["policy"] == "AT1")
        organ = mean(v for k,v in labels.items() if k in ORGAN_IDS)
        lesion = mean(v for k,v in labels.items() if k in LESION_IDS)
        self.assertAlmostEqual(organ, float(row["organ_macro_dice"]), places=12)
        self.assertAlmostEqual(lesion, float(row["lesion_macro_dice"]), places=12)
        self.assertAlmostEqual((organ+lesion)/2, float(row["balanced_dice"]), places=12)


if __name__ == "__main__":
    unittest.main()
