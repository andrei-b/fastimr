import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from fastimr import InlineVerifier, _alphabet, _print, _print_choice, _variants


class SymbolTests(unittest.TestCase):
    def test_membership_keeps_the_set_when_rechecking_a_weak_variable(self):
        verify = _print_choice.verify_symbols
        for symbol, letter in ((r"\chi", "x"), (r"\mathcal{Y}", "y")):
            suffix = r"\in\mathbb{R}^{n}."
            old, new = symbol + suffix, letter + suffix
            self.assertTrue(verify(old, new, .99, .82))
            self.assertFalse(verify(old, new, .96, .82))
            self.assertFalse(verify(old, new, .99, .96))
            self.assertFalse(verify(old, new.replace("R", "Z"), .99, .82))
            self.assertFalse(verify(old, new.replace("^{n}", ""), .99, .82))
            self.assertFalse(verify(old, new[:-1], .99, .82))

    def test_short_operands_need_the_same_operator(self):
        verify = _print_choice.verify_symbols
        for old, new in (("x+", "x+y"), (r"x+_{\mathcal{Y}}", "x+y"), ("x+_{y}", "x+y"),
                         (r"X\rightarrow\infty", r"x\rightarrow\infty"), ("=0", r"\chi=0"),
                         ("p_{1}", r"\rho_{1}"), ("x(X)", r"\mathbf{x}(x)")):
            with self.subTest(old=old):
                self.assertTrue(verify(old, new, .99, .82))
                self.assertFalse(verify(old, new, .84, .82))
        for old, new in (("-x", "y-x"), ("x-", "x-y"), ("x+", "a+b"),
                         ("x+_{j}", "x+y"), ("y+Y", "x+y"), ("X+X", "x+X"),
                         ("p_{2}", r"\rho_{1}"), (r"x\rightarrow y", r"X\in y")):
            with self.subTest(old=old):
                self.assertFalse(verify(old, new, .999, .8))

    def test_details_preserve_the_other_operands_and_their_levels(self):
        verify = _print_choice.verify_symbols
        for old, new in (("x_{2}", "x_{2k}"), ("a^{3},", "a^{3n},"),
                         ("X_{i}-2", "x_{i-2}"), ("D_{4}", "D_{+}"),
                         ("f(x)", "f'(x)"), ("(3^{z})", "(3^{2})"),
                         (r"\Gamma-1A=B", r"\Gamma^{-1}A=B"),
                         (r"\psi(3+2)", r"\psi(3n+2)"), (r"A\cap B", r"A\cap B_{-}")):
            with self.subTest(old=old, new=new):
                self.assertTrue(verify(old, new, .99, .84))
                self.assertFalse(verify(old, new, .85, .84))
        for old, new in (("x_{2}", "x^{2k}"), ("a^{3},", "b^{3n},"),
                         ("X_{i}+2", "x_{i-2}"), ("x+4", "x_{+}"),
                         ("f(x)", "g'(x)"), ("(x^{z})", "(x^{2})"),
                         (r"\Gamma-1A=B", r"\Gamma^{-2}A=B"),
                         (r"\psi(3+2)", r"\phi(3n+2)"), (r"A\cup B", r"A\cap B_{-}")):
            with self.subTest(old=old, new=new):
                self.assertFalse(verify(old, new, .999, .84))

    def test_confirmed_changes_keep_script_structure(self):
        verify = _print_choice.verify_symbols
        for old, new in (("x=y", "X=y"), ("A(t)", r"\Delta(t)"),
                         (r"z=\alpha x", r"Z=\alpha x"), ("lxl", "|x|")):
            with self.subTest(old=old):
                self.assertTrue(verify(old, new, .98, .87))
                self.assertFalse(verify(old, new, .93, .87))
                self.assertFalse(verify(old, new, .98, .995))
        for old, new in (("a=b", "a+b"), ("f(a)", r"f(\alpha)"),
                         ("A_{x}=y", "A_{X}=y"), ("X+X=y", "x+X=y"),
                         (r"\mathbb{X}=y", "X=y"), ("a=t", "a=T_{1}"),
                         ("Xy", "xy"), (r"\chi a", r"\chia")):
            with self.subTest(old=old):
                self.assertFalse(verify(old, new, .99, .71))

    def test_greek_correction_requires_a_repeat_reading(self):
        verifier = InlineVerifier()
        image = Image.new("L", (22, 38), 255)
        self.assertIsNone(verifier.confirm_symbol(image, "O", .96))
        with patch.object(verifier, "symbol", side_effect=[(r"\theta", .99), ("O", .999)]):
            self.assertIsNone(verifier.confirm_symbol(image, "O", .7))
        with patch.object(verifier, "symbol", return_value=(r"\theta", .99)) as predict:
            self.assertEqual(verifier.confirm_symbol(image, "O", .7), (r"\theta", .99))
            self.assertNotEqual(predict.call_args_list[0].args[0].size, predict.call_args_list[1].args[0].size)
            self.assertIsNone(verifier.confirm_symbol(image, "O_{1}", .7))
            self.assertIsNone(verifier.confirm_symbol(image, "=", .7))
            self.assertEqual(predict.call_count, 2)

    def test_isolated_symbol_rejects_multiple_marks(self):
        verifier = InlineVerifier()
        image = Image.new("L", (46, 32), 255)
        self.assertIsNone(verifier.symbol(image))
        draw = ImageDraw.Draw(image)
        draw.rectangle((4, 6, 16, 29), fill=0)
        draw.rectangle((23, 8, 35, 29), fill=0)
        self.assertIsNone(verifier.symbol(image))

    def test_currency_veto_uses_every_view(self):
        verifier = InlineVerifier()
        verifier._print = Mock()
        image = Image.new("L", (36, 34), 255)
        ImageDraw.Draw(image).ellipse((3, 5, 28, 29), outline=0, width=3)
        scores = np.zeros((3, len(_print.LABELS)))
        scores[:, _print.LABELS.index(r"\in")] = .995
        verifier._print.model.predict.return_value = scores, None
        verifier._print.variants = variants = _variants.VariantReader()
        variants._model = Mock()
        probs = np.zeros((3, len(_variants.LABELS)))
        probs[:, _variants.LABELS.index("∈")] = 1.
        variants._model.run.return_value = [probs]
        self.assertEqual(verifier.symbol(image), (r"\in", .995))
        for sign in "§@£€$εϵ":
            probs[1] = 0.
            probs[1, _variants.LABELS.index(sign)] = 1.
            self.assertIsNone(verifier.symbol(image))
        probs[1] = 0.
        probs[1, _variants.LABELS.index("?")] = .82
        for sign in "$§":
            probs[1, _variants.LABELS.index(sign)] = .09
        self.assertIsNone(verifier.symbol(image))
        probs[1] = probs[0]
        scores[2, _print.LABELS.index(r"\in")] = .93
        self.assertIsNone(verifier.symbol(image))

    def test_style_does_not_change_arguments_or_scripts(self):
        for original, candidate in (("y", r"\mathcal{Y}"), ("x", r"\mathbf{x}"),
                                    (r"\chi", r"\boldsymbol{\chi}"), ("x", r"\boldsymbol{x}")):
            with self.subTest(candidate=candidate):
                self.assertTrue(_print_choice.accept("T("+original+")", "T("+candidate+")", .99, gated=True))
        self.assertIsNone(_variants.variant("x", "𝒴", .999))
        self.assertIsNone(_variants.variant("y", "𝒴", .94))
        heavy_chi = [("𝛘", .94), ("𝛘", .97)]
        self.assertEqual(_variants.confirmed_weight(r"\chi", heavy_chi), r"\boldsymbol{\chi}")
        self.assertIsNone(_variants.confirmed_weight("x", heavy_chi))
        self.assertIsNone(_variants.confirmed_weight(r"\chi", [("𝛘", .99), ("χ", .99)]))
        boxes = ((0, 0, 5, 30), (8, 4, 28, 25), (30, 0, 36, 30))
        heavy = np.full((30, 36), 255, np.uint8)
        reader = _variants.VariantReader()
        reader.predict = Mock(return_value=[("𝛘", .999)])
        self.assertIsNone(reader.styled("(x)", ("", "", ""), boxes, heavy, {}))
        self.assertIsNone(reader.styled("(x)", ("", "^", ""), boxes, heavy, {}))
        heavy[:, 1:5] = 0
        self.assertEqual(reader.styled("(x)", ("", "", ""), boxes, heavy, {}),
                         ["(", r"\boldsymbol{\chi}", ")"])

    def test_compact_calculus_is_not_an_arbitrary_suffix(self):
        for text in (r"\partial x", r"\nabla\phi", r"\int xdx,", r"\int_{0}^{1}dt"):
            self.assertIsNotNone(_alphabet._CALCULUS.fullmatch(text))
        for text in (r"\partial", r"\intended", r"\int word", r"\partial x+1", r"\int a+b"):
            self.assertIsNone(_alphabet._CALCULUS.fullmatch(text))


if __name__ == "__main__":
    unittest.main()
