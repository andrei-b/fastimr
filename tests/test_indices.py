from pathlib import Path
import unittest

from PIL import Image

from fastimr import InlineVerifier, Reader


def sample(n):
    return Path(__file__).with_name("data") / f"indices-{n:02}.png"


class IndexTests(unittest.TestCase):
    def test_inline_keeps_mark_together(self):
        images = [sample(n) for n in (1, 2, 3, 4, 10, 12, 13)]
        readings = Reader().recognize_many(images)
        self.assertEqual([r.latex for r in readings],
                         ["g_{ab}", "g^{ad}", "A^{-1}", "T^{cd}.", "g_{ab}(x)", "A^{1}", "g_{a}b"])
        self.assertIn("A^{1}", [r.latex for r in readings[2].alternatives])
        self.assertEqual(Reader("script").recognize(sample(3)).latex, "A^{1}")

    def test_check_geometry_and_evidence(self):
        verifier = InlineVerifier()
        for n, text, expected in [
            (1, "g_{a}", "g_{ab}"), (1, "g^{a}", None),
            (2, "g^{d}", "g^{ad}"), (2, "q^{d}", None),
            (3, "A", "A^{-1}"), (3, "A_{1}", None), (12, "A", None),
            (4, "T^{c}.", "T^{cd}."), (4, "T^{c},", None), (13, "g_{a}b", None),
            (9, "Q^{n}", "Q^{n}"), (10, "g_{a}(x)", "g_{ab}(x)"),
            (14, "X^{x}", r"X^{\ast}"), (14, "X", r"X^{\ast}"),
            (15, "X", None), (16, "X", None), (17, "X", None),
            (11, r"g\in G", r"g\in G"), (11, r"p\in G", None),
        ]:
            with self.subTest(n=n, text=text), Image.open(sample(n)) as image:
                result = verifier.check(image, text, .69)
                self.assertEqual(result and result[0], expected)
        with Image.open(sample(3)) as image:
            self.assertIsNone(verifier.check(image, "A", .10))

    def test_only_retry_confirmed_parentheses(self):
        reader = Reader("expression")._reader
        for n, text, expected in [
            (5, "(/r^{2}).", "(1/r^{2})."), (6, "(>R),", "(r>R),"),
            (6, "(>R).", None), (6, "(<R),", None), (7, "(>R),", None),
            (8, "(xy)", None),
        ]:
            with self.subTest(n=n, text=text), Image.open(sample(n)) as image:
                votes = [(text, .50, False)] * 4
                self.assertIsNone(reader._retry_group(image, votes[:2]))
                result = reader._retry_group(image, votes)
                self.assertEqual(result and result[0], expected)
