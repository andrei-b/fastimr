from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from fastimr import Reader, _expression as expr

DATA = Path(__file__).parent / "data"


class ExpressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inline = Reader()
        cls.expression = Reader("expression")

    def test_inline_operators(self):
        for i, expected in {
            1: r"A\longrightarrow B",
            2: r"\lambda\tau=\lambda.",
            3: "i+j>0.",
            4: r"F=\mathbb{L}Y",
            5: r"\mathcal{L}(2)/\mathcal{L}(1)\times\mathcal{L}(1)",
            6: r"X\wedge_{\mathcal{L}}Y",
            7: r"S\longrightarrow M",
            8: r"\gamma\tau=\gamma.",
        }.items():
            for reader in (self.expression, self.inline):
                with self.subTest(case=i, reader=reader):
                    answer = reader.recognize(DATA / f"inline-expressions-{i}.png")
                    self.assertIsNotNone(answer)
                    self.assertEqual(answer.latex, expected)

    def test_compact_notation(self):
        expected = ["F'", r"L^{\ast}", "E(L)", r"S(\alpha,\beta)",
                    "(A_{1},s_{1})", "(S^{3},K_{1})", "(S^{3},K_{2}),"]
        paths = [DATA / f"compact-{i}.png" for i in range(1, len(expected)+1)]
        for reader in (self.expression, self.inline):
            self.assertEqual([x.latex if x else None for x in reader.recognize_many(paths)], expected)

    def test_pair_split_preserves_accents(self):
        image = Image.new("L", (84, 48), 255)
        pen = ImageDraw.Draw(image)
        for rect in [(0, 3, 5, 46), (9, 12, 31, 40), (36, 32, 40, 45),
                     (45, 12, 71, 40), (79, 3, 83, 46)]:
            pen.rectangle(rect, fill=0)
        votes = [("(A,B)", .45, False)] * 3
        self.assertIsNotNone(expr.pair_crops(image, votes))
        pen.line((14, 4, 25, 4), fill=0, width=2)
        self.assertIsNone(expr.pair_crops(image, votes))

    def test_compact_votes(self):
        strong = ("X'", .97, False)
        self.assertIsNone(expr.consensus([strong, strong, ("X'", .60, False)]))
        self.assertEqual(expr.consensus([strong]*3), ("X'", .97))
        for text in ("He'", "word(x)", "A(x,)", "(x,y", "x_{2}", "y''"):
            self.assertIsNone(expr.consensus([(text, .99, False)]*5))
        self.assertEqual(expr.consensus([strong]*3 + [("x=y", .95, True)]*2), ("x=y", .95))

    def test_no_dropped_tokens_or_broken_delimiters(self):
        self.assertEqual(len(expr.SYMBOLS), len(expr.INDEX))
        self.assertFalse(expr.valid([]))
        self.assertFalse(expr.valid(["x", "_{i}"]))
        self.assertFalse(expr.valid(["=", "x"]))
        self.assertFalse(expr.valid(["x", "=", "("]))
        self.assertFalse(expr.valid(["x", "=", "(", "y", "]"]))
        self.assertFalse(expr.valid(["x", "=", "y", "+"]))
        self.assertFalse(expr.valid(["x", "=", "y", "_{1}", "_{i}"]))
        self.assertTrue(expr.valid(["x", "_{1}", "=", "y", "."]))

    def test_scan_edge_requires_a_gap(self):
        clean = Image.new("L", (80, 16), 255)
        draw = ImageDraw.Draw(clean)
        draw.rectangle((0, 0, 12, 15), fill=0)
        draw.line((55, 0, 72, 0), fill=0)
        self.assertIs(expr.clean_edges(clean), clean)
        damaged = Image.new("L", (80, 20), 255)
        damaged.paste(clean, (0, 4))
        ImageDraw.Draw(damaged).line((32, 0, 34, 0), fill=0)
        cleaned = expr.clean_edges(damaged)
        self.assertEqual(cleaned.height, 19)
        self.assertEqual(cleaned.getpixel((58, 3)), 0)

    def test_script_compatibility_and_order(self):
        pair = Image.new("L", (42, 40), 255)
        draw = ImageDraw.Draw(pair)
        draw.text((1, 10), "x", fill=0, font_size=26)
        draw.text((20, 0), "2", fill=0, font_size=16)
        script = Reader("script").recognize(pair)
        self.assertEqual(script.latex, "x^{2}")
        arrow = DATA / "inline-expressions-1.png"
        blank = Image.new("L", (64, 16), 255)
        answers = self.inline.recognize_many([pair, blank, arrow] * 12)
        self.assertEqual(answers[::3], [script] * 12)
        self.assertEqual(answers[1::3], [None] * 12)
        self.assertEqual([x.latex for x in answers[2::3]], [r"A\longrightarrow B"] * 12)


if __name__ == "__main__":
    unittest.main()
