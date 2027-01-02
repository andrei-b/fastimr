import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

from fastimr import ConfidenceModel, Reader


class ConfidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.crop = Image.new("L", (48, 40), 255)
        draw = ImageDraw.Draw(cls.crop)
        draw.text((1, 10), "x", fill=0, font_size=26)
        draw.text((20, 0), "2", fill=0, font_size=16)
        cls.model = ConfidenceModel()

    def test_same_score_different_ink_support(self):
        correct = self.model.estimate(self.crop, "x^{2}", .95)
        wrong = self.model.estimate(self.crop, "x^{8}", .95)
        self.assertGreater(correct, wrong)
        self.assertGreater(correct, self.model.estimate(self.crop, "x_{2}", .95))

    def test_review_model_cannot_change_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "local.json"
            original = Path(__file__).parents[1] / "src/fastimr/models/inline-confidence.json"
            data = json.loads(original.read_text())
            data["weights"] = dict.fromkeys(data["weights"], 0.)
            path.write_text(json.dumps(data))
            local = ConfidenceModel(path)
            result = Reader(confidence_model=local).recognize(self.crop)
            baseline = Reader().recognize(self.crop)
            self.assertEqual(result.review_confidence, .5)
            self.assertEqual((result.latex, result.confidence, result.math_score, result.alternatives),
                             (baseline.latex, baseline.confidence, baseline.math_score, baseline.alternatives))
            crop = path.with_suffix(".png")
            self.crop.save(crop)
            raw = subprocess.check_output([sys.executable, "-m", "fastimr", "--confidence-model", path, crop])
            self.assertEqual(json.loads(raw)[0]["review_confidence"], .5)
            with self.assertRaises(ValueError):
                Reader("display", confidence_model=local)
            data["weights"]["bias"] = float("nan")
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                ConfidenceModel(path)

    def test_abstentions_and_unscored_modes(self):
        self.assertIsNone(Reader().recognize(Image.new("L", self.crop.size, 255)))
        self.assertIsNone(Reader("script").recognize(self.crop).review_confidence)
        for value in (0., 1.):
            self.assertTrue(0 < self.model.estimate(self.crop, "x", value) < 1)
        for value in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                self.model.estimate(self.crop, "x", value)

    def test_calibration_weights_distinct_crops_and_separates_pages(self):
        script = Path(__file__).parents[1] / "training/calibrate_confidence.py"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.crop.save(path / "x.png")
            reviews, validation = path / "data.jsonl", path / "other.jsonl"
            correct = dict(page="A-3", id=1, image="x.png", latex="x^{2}", confidence=.95, correct=True)
            wrong = dict(correct, id=2, latex="x^{3}", correct=False)
            reviews.write_text(json.dumps(correct) + "\n" + json.dumps(wrong) + "\n")
            validation.write_text(json.dumps(correct) + "\n")
            target = path / "review.json"
            cmd = [sys.executable, script, reviews, target, "--test", validation]
            invalid = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn(b"pages overlap", invalid.stderr)
            self.assertFalse(target.exists())
            validation.write_text(json.dumps(dict(correct, page="A-4")) + "\n")
            self.assertIn(b"Fitted Brier", subprocess.check_output(cmd))
            initial = ConfidenceModel(target)
            with reviews.open("a") as out:
                out.write(json.dumps(wrong) + "\n")
            subprocess.check_output(cmd)
            for a, b in zip(initial.weights, ConfidenceModel(target).weights, strict=True):
                self.assertAlmostEqual(a, b)
