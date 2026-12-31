from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from fastimr import Reader, _display, _formula as fm, _special

DATA = Path(__file__).parent / "data"


def sample(i):
    return DATA / f"compound-{i}.png"


class FormulaTests(unittest.TestCase):
    def test_ctc_token_boundaries(self):
        target = r"\sum_{i=1}^{n}\frac{x_{1}}{k}\otimes\int_{a}^{b}\sqrt{z^{2}}\in X"
        parts = fm.tokens(target)
        self.assertIn("_{1}", parts)
        self.assertIn("^{2}", parts)
        self.assertEqual(parts[:6], [r"\sum_{", "i", "=", "1", "}^{", "n"])
        self.assertEqual(len(fm.SYMBOLS), len(fm.INDEX))
        self.assertEqual(fm.latex([fm.INDEX[c] for c in parts]), target)
        for text in ("a=b+", "a+b=c∩", "a⊗b∩∩c=d", "a⊗b=(c+d", "a⊗b+c=d)"):
            self.assertFalse(fm._valid_chain(tuple(text)))
        self.assertTrue(fm._valid_chain(tuple("a⊗b+c=d")))

    def test_reading_order_comes_from_ink(self):
        with Image.open(sample(5)) as image:
            layout = _display.prepare(image)
        target = fm.tokens(r"\frac{x}{\frac{y}{z}}\otimes\sqrt{a}=\frac{a+b}{c}")
        seq = fm.strip(layout.tokens)
        self.assertTrue(seq.aligned(target))
        self.assertFalse(seq.aligned(fm.tokens(r"\frac{x}{y}\otimes\sqrt{a}=\frac{a+b}{c}")))
        self.assertEqual(seq.pixels.shape[-1] % 64, 0)
        self.assertEqual(len(seq.spans), 7)
        for left, right in seq.spans:
            self.assertFalse(set(range(left, right)).intersection(seq.markers))
            self.assertGreater(seq.pixels[:, :, left*4:right*4].max(), .5)
        with patch.object(fm, "LIMIT", 64):
            self.assertIsNone(fm.strip(layout.tokens))

    def test_full_line_and_visual_agreement(self):
        reader = fm.FormulaReader(Path(fm.__file__).with_name("models"))
        with Image.open(sample(1)) as image:
            answer = reader.chain(image, ["⊗", "⊕"])
            self.assertEqual(answer[0], r"x+y\otimes z=a\oplus b-c")
            self.assertIsNone(reader.chain(image, ["⊕", "⊗"]))
        for mode in ("inline", "line", "expression"):
            answers = Reader(mode).recognize_many([sample(1), sample(2)])
            self.assertEqual(answers[0].latex, answer[0])
            self.assertEqual(answers[1].latex, r"A\cap B\cup C\subset D\cap E\cup F")

    def test_existing_chain_keeps_letters_and_punctuation(self):
        reader = _special.SpecialReader(Path(fm.__file__).with_name("models"))
        with Image.open(sample(1)) as image:
            previous = (r"\chi+y\otimes z=a\oplus b-c.", .95)
            with patch.object(reader, "_segments", return_value=previous):
                self.assertEqual(reader.read(image, None), previous)
            self.assertIsNone(reader._formula)
            # Missing operators can trigger a complete retry.
            with patch.object(reader, "_segments", return_value=("x+yz=ab-c", .99)):
                self.assertEqual(reader.read(image, None)[0], r"x+y\otimes z=a\oplus b-c")

    def test_nested_and_mixed_displays(self):
        expected = [r"\frac{\sqrt{x}}{y}+\frac{1}{2}=\sqrt{a}\otimes\frac{3}{4}",
                    r"\sum_{i=1}^{n} \frac{a_{i}}{x}\oplus\int_{0}^{1} \frac{b}{y}=\sqrt{z}",
                    r"\frac{x}{\frac{y}{z}}\otimes\sqrt{a}=\frac{a+b}{c}"]
        answers = Reader("display").recognize_many(sample(i) for i in (3, 4, 5))
        self.assertEqual([a.latex for a in answers], expected)
        with Image.open(sample(4)) as image:
            parts = _display.prepare(image).tokens
        # Simulate one missing limit and one reliable operator.
        entries = [(None, True)] * sum(not isinstance(t, str) for t in parts)
        entries[4] = ((r"\oplus", .99), False)
        model = fm.FormulaReader(Path(fm.__file__).with_name("models"))
        model.display(parts, entries, [4])
        self.assertEqual(entries[0][0][0], "i=1")
        self.assertEqual(entries[4], ((r"\oplus", .99), False))
        self.assertEqual(_display.assemble(parts, iter(x for x, _ in entries))[0], expected[1])


if __name__ == "__main__":
    unittest.main()
