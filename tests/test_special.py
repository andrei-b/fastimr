import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

from PIL import Image, ImageOps

from fastimr import Reader, _special

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
try:
    from complex_scans import LongComposer, sources
    from scan_chains import Piece
finally:
    sys.path.pop(0)


def sample(i):
    return Path(__file__).parent / "data" / f"special-{i:02}.png"


class SpecialTests(unittest.TestCase):
    def test_compact_symbols_and_chains(self):
        cases = {
            1: r"pm+q\ell",
            2: r"g(L_{1}\sharp L_{2})=g(L_{1})+g(L_{2})",
            3: r"\sigma(L_{1}\sharp L_{2})=\sigma(L_{1})+\sigma(L_{2})",
            6: r"A\cap B\subset C\cup D",
            7: r"a\otimes b\oplus c\in X",
            13: r"\partial X\subset Y",
            14: r"a\pm b",
            15: r"A=\psi^{-1}(Y)",
            16: r"f^{-1}(x)",
            17: r"B=T^{-2}(Z)",
        }
        for mode in ("expression", "line", "inline"):
            reader = Reader(mode)
            answers = reader.recognize_many(sample(i) for i in cases)
            for i, answer in zip(cases, answers, strict=True):
                with self.subTest(mode=mode, i=i):
                    self.assertIsNotNone(answer)
                    self.assertEqual(answer.latex, cases[i])

    def test_raised_minus_needs_a_complete_signed_digit(self):
        reader = Reader("expression")._reader.special
        # A positive power, subtraction, a subscript, a longer mark and an
        # unmarked function must never be reduced to the same inverse.
        original = (r"A=\psi(Y)", .98)
        for i in (18, 19, 20, 21, 22):
            with self.subTest(i=i), Image.open(sample(i)) as image:
                self.assertEqual(reader.read(image, original), original)
        with Image.open(sample(15)) as image:
            answer = reader.read(image, original)
            self.assertEqual(answer[0], r"A=\psi^{-1}(Y)")
            # A bare inverse still works if the crop ends before the argument.
            parts = reader.glyphs(image)
            left = parts[2][0][0]
            right = parts[4][0][2]
            power = image.crop((left, 0, right, image.height))
            self.assertEqual(Reader().recognize(power).latex, r"\psi^{-1}")

    def test_display_connectors(self):
        cases = {
            4: r"\frac{x}{y}\otimes\frac{a}{b}\in\frac{p}{q}",
            5: r"\frac{a}{2}\oplus\frac{b}{3}\neq\frac{c}{4}",
            8: r"\sqrt{x}\cap\sqrt{y}\subseteq\sqrt{A}",
            9: r"\frac{1}{2}\leq\frac{3}{4}",
            10: r"\frac{A}{B}\longrightarrow\frac{C}{D}",
            11: r"\sum_{i=1}^{n} \frac{a_{i}}{x}\otimes\int_{0}^{1} \frac{x}{y}",
            12: r"\frac{1}{2}\times\frac{2}{3}\pm\frac{3}{4}",
        }
        reader = Reader("display")
        for i, expected in cases.items():
            with self.subTest(i=i):
                self.assertEqual(reader.recognize(sample(i)).latex, expected)

    def test_incomplete_or_uncertain_sequences(self):
        def parts(text):
            return [((i*16, 0, i*16+12, 20), char, .999) for i, char in enumerate(text)]

        for text in ("ℓ+", "(x♯y", "x♯♯y", "x♯y)", "ℓword", "ℓ", "∂∈X", "x=∂"):
            self.assertIsNone(_special._compact(parts(text)))
        uncertain = parts("x♯y")
        uncertain[1] = (uncertain[1][0], "♯", .5)
        self.assertIsNone(_special._compact(uncertain))
        self.assertEqual(len(set(_special.LABELS)), len(_special.LABELS))
        self.assertEqual(_special._join([r"\ell", "x", r"\in", r"\Omega"]), r"\ell x\in\Omega")

    def test_composite_provenance(self):
        def make(char):
            return Piece(Image.new("L", (32, 32), 0), char, 16, f"paper/1/{char}")

        pools = {"single": [make("x")], "term": [make("ab")], "∪": [make("∪")], "∈": [make("∈")]}
        im, rec = LongComposer(pools, random.Random(26)).equation("chain")
        other, repeated = LongComposer(pools, random.Random(26)).equation("chain")
        self.assertEqual(im.tobytes(), other.tobytes())
        self.assertEqual(rec, repeated)
        self.assertGreaterEqual(len(rec["operators"]), 5)
        for op in rec["operators"]:
            self.assertIn(op["source"], rec["sources"])
            self.assertIn(_special.tex(op["label"]), rec["text"])
            self.assertIsNotNone(ImageOps.invert(im.crop(op["box"])).getbbox())

    def test_signs_cannot_reuse_a_held_out_article(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind, split in (("terms", "train"), ("operators", "train"), ("signs", "test")):
                folder = root / kind
                folder.mkdir()
                data = [dict(split=split, source="paper/1/1", image="x.png", text="x", axis=4)]
                (folder / "pieces.json").write_text(json.dumps(data))
                for name in ("x", "int", "sum", "sqrt"):
                    Image.new("L", (8, 8), 0).save(folder / (name + ".png"))
            with self.assertRaisesRegex(ValueError, "Overlapping article"):
                sources(root / "terms", root / "operators", root / "signs", "train")


if __name__ == "__main__":
    unittest.main()
