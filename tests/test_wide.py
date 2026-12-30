from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from fastimr import Reader, _line


DATA = Path(__file__).parent / "data"
SUM = "+".join(str(i) for i in range(101, 119)) + "=1971"
ALGEBRA = "a_{1}+b_{2}+c_{3}+x^{2}+y^{2}+z^{2}=x^{2}+y^{2}+z^{2}+a_{1}+b_{2}+c_{3}"
TERMS = "2a+3b+4c+5d+6x+7y+8z=8z+7y+6x+5d+4c+3b+2a"


class WideTests(unittest.TestCase):
    def test_mixed_widths_and_batch_limits(self):
        reader = Reader("line")
        short = DATA / "line-1.png"
        self.assertEqual(reader.recognize(short).latex, "12+34=46")
        self.assertIsNone(reader._reader.wide)
        paths = [DATA / "wide-sum.png", short, DATA / "wide-algebra.png"] * 12
        self.assertEqual([r.latex for r in reader.recognize_many(paths)],
                         [SUM, "12+34=46", ALGEBRA] * 12)

    def test_inline_keeps_both_ends(self):
        for mode in ("expression", "inline"):
            with self.subTest(mode=mode):
                reader = Reader(mode)
                self.assertEqual(reader.recognize(DATA / "wide-algebra.png").latex, ALGEBRA)
                self.assertEqual(reader.recognize(DATA / "wide-sum.png").latex, SUM)

    def test_arrows_are_not_minus_signs(self):
        image = DATA / "wide-sequence.png"
        expected = r"\longrightarrow ".join(c + "(x)" for c in "ABCDEFGHLMNP")
        self.assertIsNone(Reader("line").recognize(image))
        for mode in ("scientific", "expression", "inline"):
            self.assertEqual(Reader(mode).recognize(image).latex, expected)

    def test_long_fraction_chain(self):
        expected = "+".join([r"\frac{1}{2}"] * 40) + "=20"
        self.assertEqual(Reader("display").recognize(DATA / "wide-fractions.png").latex, expected)

    def test_aligned_rows(self):
        block = Image.new("L", (1250, 120), 255)
        for i, name in enumerate(("wide-algebra.png", "wide-terms.png")):
            with Image.open(DATA / name) as im:
                block.paste(im, (10, 10 + 60*i))
        expected = r"\\".join(row.replace("=", "&=") for row in (ALGEBRA, TERMS))
        self.assertEqual(Reader("multiline").recognize(block).latex,
                         r"\begin{aligned}" + expected + r"\end{aligned}")

    def test_sentence_stop_and_script(self):
        im = Image.new("L", (120, 25), 255)
        pen = ImageDraw.Draw(im)
        pen.rectangle((0, 0, 100, 24), fill=0)
        pen.rectangle((110, 21, 113, 24), fill=0)
        self.assertEqual(_line.equation_ink(im).width, 110)
        pen.rectangle((110, 11, 113, 23), fill=0)
        self.assertEqual(_line.equation_ink(im).width, 114)

    def test_unreadable_width_is_rejected(self):
        im = Image.new("L", (6000, 15), 255)
        ImageDraw.Draw(im).rectangle((0, 0, 5999, 12), fill=0)
        for mode in ("line", "scientific", "expression", "inline"):
            self.assertIsNone(Reader(mode).recognize(im))
