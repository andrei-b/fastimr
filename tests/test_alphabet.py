from pathlib import Path
import unittest

from PIL import Image

from fastimr import InlineVerifier, Reader

DATA = Path(__file__).with_name("data")


class AlphabetTests(unittest.TestCase):
    def test_inline_uses_alphabets_without_changing_script_reader(self):
        images = [DATA / f"alphabets-{n}.png" for n in range(1, 9)]
        readings = Reader().recognize_many(images)
        self.assertEqual([r.latex.replace(" ", "") for r in readings],
                         [r"\mathfrak{S}_{0}", r"\mathbb{R}^{3}", r"\mathcal{F}_{2}",
                          r"\Theta_{0}", "x=y", "x-y", "p'", "p^{i}"])
        self.assertEqual(Reader("script").recognize(images[1]).latex, "R^{3}")
        self.assertIn("R^{3}", [r.latex for r in readings[1].alternatives])

    def test_script_geometry_and_confidence(self):
        verifier = InlineVerifier()
        with Image.open(DATA / "alphabets-1.png") as image:
            self.assertEqual(verifier.check(image, r"\Theta _{0}", .92)[0], r"\mathfrak{S}_{0}")
            self.assertIsNone(verifier.check(image, r"\Theta _{1}", .92))
            self.assertIsNone(verifier.check(image, "S^{0}", .96))
            self.assertIsNone(verifier.check(image, "S_{0}", .12))
        with Image.open(DATA / "alphabets-4.png") as image:
            self.assertIsNone(verifier.check(image, r"\Theta _{0}", .91))

    def test_check_punctuation_and_operator_ink(self):
        verifier = InlineVerifier()
        for n, text, expected in [(5, "x=y", None), (6, "x=y", "x-y"),
                                  (7, "p'", None), (8, "p'", "p^{i}")]:
            with Image.open(DATA / f"alphabets-{n}.png") as image:
                result = verifier.check(image, text, .95)
                self.assertEqual(result and result[0], expected)
        self.assertIsNone(verifier.check(Image.new("L", (40, 20), 255), "a=b", .95))
