from pathlib import Path
import unittest

from PIL import Image

from fastimr import InlineVerifier, Reader, _letters


def sample(n):
    return Path(__file__).with_name("data") / f"letters-{n:02}.png"


class LetterTests(unittest.TestCase):
    def test_command_boundaries(self):
        for text, expected in [("μν", r"\mu\nu"), ("μi", r"\mu i"), ("iμ", r"i\mu"),
                               ("εϵ", r"\varepsilon\epsilon"), ("ϕφ", r"\phi\varphi")]:
            self.assertEqual(_letters.latex(text), expected)

    def test_inline_letters_and_pairs(self):
        examples = {
            1: r"T(\tau)", 2: "T(r)", 4: r"\varphi(g)", 5: r"\phi(g)",
            6: r"T_{\mu\nu}", 7: r"R^{\alpha\beta}", 8: r"A_{i\mu}", 9: r"A_{\mu i}",
            10: r"\Gamma^{ij}", 11: r"\lambda_{ij}", 12: "g_{ij}", 13: "g_{i}j",
            14: "g_{ii}", 15: r"Q(\varepsilon)", 17: r"M_{\alpha}", 18: r"\theta_{mn}",
            19: r"\varphi_{i}", 20: r"\phi_{i}", 21: r"T_{\mu\nu}(x)", 22: r"\lambda_{ij}(x)",
            23: "T_{i}x", 24: "T_{ix}", 25: r"T_{\mu}x",
            26: r"A_{\alpha\beta}", 27: r"A_{\alpha}\beta",
        }
        results = Reader().recognize_many(sample(n) for n in examples)
        for (n, expected), result in zip(examples.items(), results, strict=True):
            with self.subTest(n=n):
                self.assertIsNotNone(result)
                self.assertEqual(result.latex, expected)
        self.assertIn(r"T_{\mu}", [v.latex for v in results[4].alternatives])
        self.assertEqual(Reader("script").recognize(sample(6)).latex, r"T_{\mu}")

    def test_check_placement_and_lookalikes(self):
        verifier = InlineVerifier()
        for n, hint, expected in [
            (1, "T(r)", r"T(\tau)"), (2, "T(r)", None),
            (3, "T(r)_{i}", r"T(\tau)_{i}"), (3, "T(r)_{1}", None),
            (6, "T_{m}", r"T_{\mu\nu}"), (6, "T^{m}", None), (6, "F_{m}", None),
            (9, r"A_{\mu}", r"A_{\mu i}"), (10, r"\Gamma ^{i}", r"\Gamma^{ij}"),
            (13, "g_{i}j", None), (16, r"\alpha ^{n}", None),
            (21, r"T_{\mu}(x)", r"T_{\mu\nu}(x)"), (23, "T_{i}x", None),
            (24, "T_{i}x", "T_{ix}"), (27, r"A_{\alpha}\beta", None),
        ]:
            with self.subTest(n=n, hint=hint), Image.open(sample(n)) as image:
                result = verifier.check(image, hint, .78)
                self.assertEqual(result and result[0], expected)
        with Image.open(sample(6)) as image:
            self.assertIsNone(verifier.check(image, "T_{m}", .15))
