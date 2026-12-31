from pathlib import Path
import unittest

from PIL import Image

from fastimr import InlineVerifier, Reader

DATA = Path(__file__).with_name("data")


class DetailTests(unittest.TestCase):
    def test_confusable_letters_preserve_context(self):
        verifier = InlineVerifier()
        instances = ("T(z)", "T(x)", "Z", "L", "Z_{i}", "L_{i}", "x", "z")
        for i, ref in enumerate(instances):
            with self.subTest(ref=ref), Image.open(DATA / f"detail-{i+1}.png") as image:
                result = verifier.check(image, instances[i ^ 1], .88)
                self.assertIsNotNone(result)
                self.assertEqual(result[0], ref)
                unchanged = verifier.check(image, ref, .88)
                self.assertTrue(unchanged is None or unchanged[0] == ref)

    def test_lowercase_z_preserves_true_capitals(self):
        verifier = InlineVerifier()
        with Image.open(DATA / "detail-8.png") as image:
            self.assertEqual(verifier.check(image, "Z", .85)[0], "z")
        with Image.open(DATA / "detail-3.png") as image:
            checked = verifier.check(image, "Z", .85)
            self.assertTrue(checked is None or checked[0] == "Z")

    def test_never_drop_scripts_or_operators(self):
        verifier = InlineVerifier()
        with Image.open(DATA / "detail-5.png") as image:
            for text in ("L^{i}", r"\mathbb{L}_{i}", "L", "L_{i}+H", "L_{ij}"):
                self.assertIsNone(verifier.check(image, text, .88))

    def test_reader_calls_and_isolated_capitals(self):
        answers = Reader().recognize_many(DATA / f"detail-{n}.png" for n in range(1, 5))
        self.assertEqual([x.latex for x in answers], ["T(z)", "T(x)", "Z", "L"])
