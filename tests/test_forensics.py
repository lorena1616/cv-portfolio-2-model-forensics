"""
Unit tests for the helper functions of assignment1_model_forensics.py.

Run from the assignment folder:
    python -m unittest discover -s tests -v
The model test is skipped if the checkpoint is not present.
"""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assignment1_model_forensics as af  # noqa: E402


class TestStatistics(unittest.TestCase):
    def test_logodds_preserves_saturated_scores(self):
        class FixedModel:
            def __call__(self, x):
                return af.torch.tensor([[100.0, -100.0], [-30.0, 30.0]])

        images = [np.zeros((224, 224, 3), dtype=np.uint8)] * 2
        np.testing.assert_allclose(af._logodds(FixedModel(), images, "cpu"), [-200, 60])

    def test_customer_comparison_uses_class_specific_background_shares(self):
        rows = []
        for bird, bg, correct, total in [
            ("landbird", "land", 3, 3), ("landbird", "water", 2, 2),
            ("waterbird", "land", 6, 12), ("waterbird", "water", 8, 8),
        ]:
            rows.extend({"bird_type": bird, "background_type": bg,
                         "predicted": bird if i < correct else "landbird"}
                        for i in range(total))
        preds = [
            {"true": info["label"], "background": info["background"],
             "predicted": af.BG_TO_CLASS[info["background"]]}
            for info in af.IMAGES.values()
        ]
        with patch.object(af, "save_csv"), patch.object(af, "save_figure"):
            result = af.task2_evaluation_shift(rows, preds)
        af.plt.close("all")
        customer = {r["class"]: r for r in result["customer"]}
        self.assertEqual(customer["waterbird"]["typical_share"], 0.5)
        self.assertEqual(customer["landbird"]["typical_share"], 1.0)
        self.assertEqual(customer["waterbird"]["composite_based_accuracy"], 0.75)
        self.assertEqual(customer["waterbird"]["observed_accuracy"], 0.5)
        self.assertEqual([r["typical_share"] for r in result["curve_points"]], [0.5, 0.95, 1.0])
        self.assertNotIn("ci95_low", result["groups"][0])

    def test_wilson_ci_known_value(self):
        lo, hi = af.wilson_ci(5, 10)
        self.assertAlmostEqual(lo, 0.237, places=3)
        self.assertAlmostEqual(hi, 0.763, places=3)

    def test_wilson_ci_bounds(self):
        for k, n in [(0, 5), (5, 5), (3, 12)]:
            lo, hi = af.wilson_ci(k, n)
            self.assertTrue(0.0 <= lo <= k / n <= hi <= 1.0)
        self.assertEqual(af.wilson_ci(0, 0), (0.0, 1.0))

    def test_anova_detects_pure_bird_effect(self):
        logodds = np.repeat(np.linspace(-4, 4, 5)[:, None], 5, axis=1)
        logodds += np.random.default_rng(0).normal(0, 0.01, logodds.shape)
        res = {r["factor"]: r for r in af.two_way_anova(1 / (1 + np.exp(-logodds)))}
        self.assertGreater(res["bird"]["eta_squared"], 0.99)
        self.assertLess(res["background"]["eta_squared"], 0.01)

    def test_anova_detects_pure_background_effect(self):
        logodds = np.repeat(np.linspace(-4, 4, 5)[None, :], 5, axis=0)
        logodds += np.random.default_rng(1).normal(0, 0.01, logodds.shape)
        res = {r["factor"]: r for r in af.two_way_anova(1 / (1 + np.exp(-logodds)))}
        self.assertGreater(res["background"]["eta_squared"], 0.99)

    def test_anova_eta_squared_sums_to_one(self):
        p = np.random.default_rng(2).uniform(0.05, 0.95, (5, 5))
        total = sum(r["eta_squared"] for r in af.two_way_anova(p))
        self.assertAlmostEqual(total, 1.0, places=2)


class TestImageManipulation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.bird = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
        self.bg = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
        self.mask = np.zeros((224, 224), bool)
        self.mask[80:140, 60:160] = True

    def test_paste_bird_keeps_bird_and_background(self):
        out = af.paste_bird(self.bird, self.mask, self.bg)
        self.assertTrue(np.array_equal(out[self.mask], np.array(self.bird)[self.mask]))
        self.assertTrue(np.array_equal(out[~self.mask], self.bg[~self.mask]))

    def test_blend_endpoints(self):
        land = np.zeros((4, 4, 3), np.uint8)
        water = np.full((4, 4, 3), 200, np.uint8)
        self.assertTrue(np.array_equal(af.blend(land, water, 0.0), land))
        self.assertTrue(np.array_equal(af.blend(land, water, 1.0), water))

    def test_remove_bird_returns_image(self):
        out = af.remove_bird(self.bird, self.mask)
        self.assertEqual(out.shape, (224, 224, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_colour_transfer_matches_target_mean(self):
        target_mean = np.array([150.0, 120.0, 100.0])
        target_std = np.array([20.0, 5.0, 8.0])
        out = af.colour_transfer(self.bg, target_mean, target_std)
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
        np.testing.assert_allclose(lab.mean(axis=0), target_mean, atol=3)

    def test_short_name(self):
        self.assertEqual(af.short("Slaty_Backed_Gull_0079_796020.jpg"), "Slaty Backed Gull")


@unittest.skipUnless(af.CHECKPOINT.exists(), "checkpoint not available")
class TestModel(unittest.TestCase):
    def test_prediction_is_probability(self):
        device = af.torch.device("cpu")
        model = af.load_model(af.CHECKPOINT, device)
        name = next(iter(af.IMAGES))
        pred, probs = af.predict(model, af.load_image(name), device)
        self.assertIn(pred, ("landbird", "waterbird"))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
