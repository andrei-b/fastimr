import json
from pathlib import Path
import subprocess
import sys
import unittest

from PIL import Image, ImageOps

from fastimr import Reader


DATA = Path(__file__).parent / "data"
DISPLAY = (
    r"\frac{1}{1+\frac{1}{x}}",
    r"\frac{\sqrt{x+1}}{2}",
    r"\sqrt{\frac{x+2}{y-1}}",
    r"\sqrt{1+\sqrt{x}}",
    r"\frac{\frac{1}{2}}{\frac{3}{4}}",
    r"\begin{pmatrix}1&2\\3&4\end{pmatrix}",
    r"A=\begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix}",
    r"\begin{pmatrix}a&b&c\\d&e&f\end{pmatrix}",
    r"\begin{bmatrix}-1\\2\\3\end{bmatrix}",
)
MULTILINE = (
    r"\begin{aligned}x+y&=3\\2x-y&=1\end{aligned}",
    r"\begin{aligned}x&=\frac{a}{b}\\y&=\sqrt{t}\end{aligned}",
    r"\begin{aligned}x&=1\\y&=2\\z&=3\end{aligned}",
)


def fixture(i):
    return DATA / f"structured-{i:02}.png"


class StructuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.display = Reader("display")
        cls.multiline = Reader("multiline")

    def test_nested_and_matrix_readings(self):
        for i, latex in enumerate(DISPLAY, 1):
            with self.subTest(case=i):
                self.assertEqual(self.display.recognize(fixture(i)).latex, latex)

    def test_mixed_models_across_batches(self):
        with Image.open(fixture(7)) as matrix:
            transparent = Image.new("RGBA", matrix.size, "black")
            transparent.putalpha(ImageOps.invert(matrix.convert("L")))
        images = [transparent, fixture(1), fixture(6), DATA / "line-1.png"] * 12
        results = self.display.recognize_many(iter(images))
        self.assertEqual([r.latex if r else None for r in results],
                         [DISPLAY[6], DISPLAY[0], DISPLAY[5], None] * 12)

    def test_incomplete_matrix(self):
        with Image.open(fixture(6)) as image:
            gray = image.convert("L")
        left, top, right, bottom = ImageOps.invert(gray).getbbox()
        w, h = right-left, bottom-top
        # Remove one entry without touching the delimiters.
        gray.paste(255, (left+int(.2*w), top, left+w//2, top+h//2))
        self.assertIsNone(self.display.recognize(gray))

    def test_multiline_and_blank(self):
        images = [fixture(10), fixture(11), Image.new("L", (20, 20), 255), fixture(12)]
        results = self.multiline.recognize_many(images)
        self.assertEqual([r.latex if r else None for r in results],
                         [MULTILINE[0], MULTILINE[1], None, MULTILINE[2]])
        for r in filter(None, results):
            self.assertTrue(.8 <= r.confidence <= 1)
            self.assertIsNone(r.math_score)
            self.assertEqual(r.alternatives, ())

    def test_multiline_rejects_single_equations(self):
        for path in [DATA / "line-4.png", DATA / "display-3.png", fixture(3), fixture(7)]:
            with self.subTest(path=path):
                self.assertIsNone(self.multiline.recognize(path))

    def test_multiline_cli(self):
        out = subprocess.check_output([sys.executable, "-m", "fastimr", "--mode", "multiline",
                                       fixture(10), fixture(1)])
        first, second = json.loads(out)
        self.assertEqual(first["latex"], MULTILINE[0])
        self.assertIsNone(second)


if __name__ == "__main__":
    unittest.main()
