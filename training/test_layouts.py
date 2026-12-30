"""Small offline checks for the data generators and training label filters."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from fastimr import _display, _line
from im2_fragments import arguments, distort
from scan_layouts import aligned, pool
from teach_layouts import canonical


class TrainingTests(unittest.TestCase):
    def test_teacher_cannot_change_script(self):
        self.assertEqual(canonical(r"\[\mathrm{x}_1\]"), canonical("x_{1}"))
        self.assertNotEqual(canonical(r"\[x^1\]"), canonical("x_{1}"))

    def test_fraction_excludes_unsupported_arguments(self):
        self.assertEqual(arguments(r"\frac { x _ { 1 } } { \infty }"), ["x_{1}", None])
        self.assertIsNone(arguments(r"\frac { 1 } { \frac { x } { y } }"))
        self.assertIsNone(arguments(r"\frac { x } { y"))

    def test_wrong_structure_is_excluded(self):
        crop = _line.Crop(Image.new("L", (4, 5)), np.zeros((1, 32, 64)))
        layout = _display.Layout([r"\sqrt", "{", crop, "}"], False)
        self.assertFalse(aligned(layout, [r"\frac", "{", ("x",), "}"]))
        self.assertEqual(aligned(layout, [r"\sqrt", "{", ("x",), "}"]), [(crop.ink, "x")])

    def test_overlapping_sources_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(source="paper/1/1", split=split) for split in ("dev", "test")]
            (root / "pieces.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "Overlapping article"):
                pool([root], "train")

    def test_noise_is_reproducible(self):
        image = Image.new("L", (20, 12), 127)
        a, b = [distort(image, np.random.default_rng(42)) for _ in range(2)]
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertNotEqual(a.getextrema()[0], a.getextrema()[1])


if __name__ == "__main__":
    unittest.main()
