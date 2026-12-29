import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

from fastimr import Reader, _line


DATA = Path(__file__).parent / "data"
CASES = (
    "12+34=46",
    "19-7=12",
    "3<5",
    "x^{2}+1=10",
    "a_{1}+a_{2}=7",
    "11+22+33+44=110",
    "x^{2}+2x+1=(x+1)^{2}",
    "a_{1}+a_{2}+a_{3}+a_{4}=20",
    r"\alpha +\beta =\gamma",
)


def fixture(i):
    return DATA / f"line-{i}.png"


def decode(*symbols):
    logits = np.full((len(symbols), len(_line.SYMBOLS)), -20, dtype=np.float32)
    for i, symbol in enumerate(symbols):
        logits[i, _line.SYMBOLS.index(symbol)] = 20
    return _line.decode(logits)


class LineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(mode="line")

    def test_equations(self):
        for i, expected in enumerate(CASES, 1):
            with self.subTest(case=i):
                result = self.reader.recognize(fixture(i))
                self.assertIsNotNone(result)
                self.assertEqual(result.latex, expected)
                self.assertTrue(.8 <= result.confidence <= 1)
                self.assertIsNone(result.math_score)
                self.assertEqual(result.alternatives, ())

    def test_mixed_widths_and_batch_boundary(self):
        blank = Image.new("L", (90, 30), 255)
        images = [fixture(3), blank, fixture(6), fixture(4)] * 12
        results = self.reader.recognize_many(iter(images))
        self.assertEqual([r.latex if r else None for r in results],
                         [CASES[2], None, CASES[5], CASES[3]] * 12)
        self.assertEqual(self.reader.recognize_many([]), [])

    def test_extreme_width(self):
        crop = Image.new("L", (800, 10), 255)
        ImageDraw.Draw(crop).line((0, 5, 799, 5), fill=0)
        self.assertIsNone(self.reader.recognize(crop))

    def test_decoder_separates_repeated_digits_and_checks_syntax(self):
        self.assertEqual(decode("1", "1", "", "1", "=", "x")[0], "11=x")
        for parts in [("",), ("x", "y"), ("x", "+"), ("x", "=", "("),
                      ("x", "=", ")", "y"), ("x", "=", "^{2}"), ("a", "=", "", "=", "b")]:
            self.assertIsNone(decode(*parts))
        self.assertIsNone(_line.decode(np.zeros((12, len(_line.SYMBOLS)))))

    def test_low_confidence_looks_like_an_equation_but_is_rejected(self):
        logits = np.zeros((3, len(_line.SYMBOLS)), dtype=np.float32)
        for t, c in enumerate("x=2"):
            logits[t, _line.SYMBOLS.index(c)] = 2.
        self.assertIsNone(_line.decode(logits))

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            Reader(mode="unknown")

    def test_line_cli(self):
        out = subprocess.check_output([sys.executable, "-m", "fastimr", "--mode", "line",
                                       fixture(1), fixture(4)])
        self.assertEqual([item["latex"] for item in json.loads(out)], [CASES[0], CASES[3]])


if __name__ == "__main__":
    unittest.main()
