import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

from fastimr import Reader


def example(base, digit, raised):
    crop = Image.new("L", (48, 40), 255)
    draw = ImageDraw.Draw(crop)
    draw.text((1, 10 if raised else 1), base, fill=0, font_size=26)
    draw.text((20, 0 if raised else 16), digit, fill=0, font_size=16)
    return crop


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()
        cls.square = example("x", "2", True)
        cls.index = example("A", "2", False)
        cls.blank = Image.new("L", (48, 40), 255)

    def test_scripts(self):
        for crop, latex in [(self.square, "x^{2}"), (self.index, "A_{2}")]:
            result = self.reader.recognize(crop)
            self.assertEqual(result.latex, latex)
            self.assertTrue(0.9 <= result.math_score <= 1)
            self.assertTrue(0 <= result.confidence <= 1)
            self.assertTrue(0 < result.review_confidence < 1)

    def test_batch_boundary_and_skipped_crops(self):
        self.assertEqual(self.reader.recognize_many([]), [])
        crops = [self.square] * 31 + [self.blank, self.index, self.square]
        results = self.reader.recognize_many(iter(crops))
        self.assertEqual([r.latex if r else None for r in results],
                         ["x^{2}"] * 31 + [None, "A_{2}", "x^{2}"])

    def test_transparent_background(self):
        rgba = Image.new("RGBA", self.square.size, "black")
        rgba.putalpha(self.square.point(lambda value: 255 - value))
        self.assertEqual(self.reader.recognize(rgba), self.reader.recognize(self.square))

    def test_wide_crop(self):
        crop = Image.new("L", (128, 10), 255)
        ImageDraw.Draw(crop).line((0, 5, 127, 5), fill=0)
        self.assertIsNone(self.reader.recognize(crop))

    def test_cli_and_path_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, blank = Path(tmp) / "square.png", Path(tmp) / "blank.png"
            self.square.save(image)
            self.blank.save(blank)
            self.assertEqual(self.reader.recognize(image).latex, "x^{2}")
            output = subprocess.check_output([sys.executable, "-m", "fastimr", image, blank])
            first, second = json.loads(output)
            self.assertEqual(first["latex"], "x^{2}")
            self.assertEqual(first["review_confidence"], self.reader.recognize(self.square).review_confidence)
            self.assertIsInstance(first["alternatives"], list)
            self.assertIsNone(second)


if __name__ == "__main__":
    unittest.main()
