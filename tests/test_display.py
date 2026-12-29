import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image, ImageOps

from fastimr import Reader, _display


DATA = Path(__file__).parent / "data"
CASES = (
    r"\frac{1}{2}+\frac{1}{4}=\frac{3}{4}",
    r"\sqrt{x+1}=3",
    r"\sum_{i=1}^{n} i=\frac{n(n+1)}{2}",
    r"\int_{0}^{1} xdx=\frac{1}{2}",
    r"\int x^{2}dx",
    r"\sum_{j=2}^{m} a_{j}",
    r"\sqrt{x^{2}+y^{2}}",
    r"\frac{x+2}{y-1}=3",
    r"\int_{a}^{b} 2tdt",
)


def fixture(i):
    return DATA / f"display-{i}.png"


class DisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(mode="display")

    def test_equations(self):
        for i, latex in enumerate(CASES, 1):
            with self.subTest(case=i):
                result = self.reader.recognize(fixture(i))
                self.assertIsNotNone(result)
                self.assertEqual(result.latex, latex)
                self.assertTrue(.8 <= result.confidence <= 1)
                self.assertIsNone(result.math_score)
                self.assertEqual(result.alternatives, ())

    def test_mixed_batch_and_transparency(self):
        with Image.open(fixture(4)) as image:
            transparent = Image.new("RGBA", image.size, "black")
            transparent.putalpha(ImageOps.invert(image.convert("L")))
        blank = Image.new("L", (50, 20), 255)
        images = [fixture(1), blank, transparent, fixture(3)] * 12
        results = self.reader.recognize_many(iter(images))
        self.assertEqual([r.latex if r else None for r in results],
                         [CASES[0], None, CASES[3], CASES[2]] * 12)

    def test_no_display_structure(self):
        for path in DATA.glob("line-*.png"):
            with self.subTest(path=path):
                self.assertIsNone(self.reader.recognize(path))
        self.assertIsNone(self.reader.recognize(Image.new("L", (150, 40), 0)))

    def test_ink_runs_join_diagonals_and_keep_separate_marks(self):
        mask = np.array([[1, 0, 1, 0, 0, 1],
                         [0, 1, 0, 0, 0, 1],
                         [1, 0, 1, 0, 0, 0]], dtype=bool)
        marks = _display.components(mask)
        self.assertEqual([(m.left, m.top, m.w, m.h) for m in marks],
                         [(0, 0, 3, 3), (5, 0, 1, 2)])

    def test_failed_fragment_does_not_shift_next_reading(self):
        layout = [r"\frac", "{", object(), "}", "{", object(), "}"]
        predictions = iter([None, ("1", .91), ("x+", .97), ("3", .97),
                            ("x", .96), ("4", .94)])
        self.assertIsNone(_display.assemble(layout, predictions))
        self.assertIsNone(_display.assemble(layout, predictions))
        self.assertEqual(_display.assemble(layout, predictions), (r"\frac{x}{4}", .94))

    def test_cli(self):
        out = subprocess.check_output([sys.executable, "-m", "fastimr", "--mode", "display",
                                       fixture(2), DATA / "line-1.png"])
        first, second = json.loads(out)
        self.assertEqual(first["latex"], CASES[1])
        self.assertIsNone(second)


if __name__ == "__main__":
    unittest.main()
