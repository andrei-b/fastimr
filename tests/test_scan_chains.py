import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
try:
    from benchmark_chains import tokens, distance
    from extra_chains import parse
    from scan_chains import Piece, combine, generate, spans
finally:
    sys.path.pop(0)


class ChainTests(unittest.TestCase):
    def test_formula_whitelist(self):
        self.assertEqual(parse(r"x _ { 1 } + \alpha ^2 = y"), "x_{1}+α^{2}=y")
        for value in (r"\input{notes}", r"\frac{a}{b}", "x^{12}", "a_i^2", "x+", "a)(", "x%y"):
            self.assertIsNone(parse(value))

    def test_linked_scripts(self):
        base = (1, (0, 0, 20, 20), "x", -1, -1)
        script = (2, (20, 12, 27, 24), "1", 2, 1)
        self.assertEqual(list(spans([base, script])), [(0, 2, "x_{1}")])
        self.assertFalse(list(spans([base, script, (3, (), "2", 1, 1)])))
        self.assertFalse(list(spans([base, (2, (), "a", 2, 1)])))

    def test_article_separation(self):
        rows = [dict(split=s, source="paper/1/1", image="x.png", text="x", axis=4)
                for s in ("train", "test")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pieces.json").write_text(json.dumps(rows))
            Image.new("L", (8, 8), 0).save(root / "x.png")
            with self.assertRaisesRegex(ValueError, "Overlapping article"):
                generate(root, root / "train", "train", 1, 2)

    def test_reproducible_composition_and_token_errors(self):
        im = Image.new("L", (32, 54), 255)
        ImageDraw.Draw(im).line((0, 0, 31, 53), width=5, fill=0)
        pieces = [Piece(im, "x", 26, "a"), Piece(im, "y", 26, "b")]
        a = combine(pieces, random.Random(101))
        b = combine(pieces, random.Random(101))
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(distance(tokens(r"\alpha x_{1}"), tokens(r"\alpha x_{2}")), 1)
        self.assertEqual(distance(tokens(r"\alpha x_{1}"), []), 3)
