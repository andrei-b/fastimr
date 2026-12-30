import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from fastimr import Reader, _spatial as sp


class SpatialTests(unittest.TestCase):
    def test_preprocessing(self):
        image = Image.new("L", (200, 140), 255)
        self.assertIsNone(sp.prepare(image))
        draw = ImageDraw.Draw(image)
        draw.rectangle((50, 20, 149, 119), outline=0, width=4)
        pixels = sp.prepare(image)
        self.assertEqual(pixels.shape, (1, 1, 192, 672))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertLess(float(pixels[0, 0, 96, 235]), 0)
        self.assertGreater(float(pixels[0, 0, 96, 336]), 0)
        np.testing.assert_array_equal(pixels, sp.prepare(image.crop((30, 10, 170, 130))))

    def test_explicit_model_directory(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "vision.onnx"):
                Reader("spatial", spatial_dir=root)
            with self.assertRaises(ValueError):
                Reader("inline", spatial_dir=root)

    def test_structure(self):
        for text in ("", "x^", r"{\mathrm}", r"\sqrt", r"\frac{x}{y", r"\begin{array}x\end{matrix}", r"}{", r"\begin"):
            self.assertFalse(sp.complete(text), text)
        self.assertTrue(sp.complete(r"\left\{x^{\frac{a}{b}}\right\}"))
        self.assertTrue(sp.complete(r"\begin{vmatrix}a&b\\c&d\end{vmatrix}"))

    def test_command_boundaries(self):
        self.assertEqual(sp.format_latex(r"\partialx+\partial y"), r"\partial x+\partial y")
        self.assertEqual(sp.format_latex(r"\intx ^ { 2 } d x"), r"\int x^{2}d x")
        self.assertEqual(sp.format_latex(r"\intop \sum_{i} x"), r"\intop \sum_{i}x")
        self.assertEqual(sp.format_latex(r"\text{a b}"), r"\text{a b}")

    def decode(self, tokens, text):
        reader = sp.SpatialReader.__new__(sp.SpatialReader)
        reader.memory = Mock()
        reader.memory.run.return_value = [object()]
        reader.decoder = Mock()
        reader.tokenizer = Mock()
        reader.tokenizer.decode.return_value = text
        sequence = iter(tokens)

        def step(_, values):
            i = int(values["position"][0, 0])
            self.assertEqual(values["past"].shape[3], i)
            self.assertEqual(values["token"].item(), tokens[i-1] if i else sp.BOS)
            logits = np.full(10, -5., dtype=np.float32)
            logits[next(sequence)] = 2.
            return logits, np.empty((8, 1, 16, i+1, 72), dtype=np.float32)

        reader.decoder.run.side_effect = step
        with patch.object(sp, "MAX_TOKENS", len(tokens)):
            return reader.decode(object())

    def test_decode_terminates_only_at_eos(self):
        self.assertIsNone(self.decode([4, 5], "x"))
        self.assertIsNone(self.decode([sp.EOS], ""))
        self.assertIsNone(self.decode([4, sp.UNKNOWN, sp.EOS], "x"))
        self.assertIsNone(self.decode([4, sp.EOS], "x^{"))
        text, confidence = self.decode([4, 5, sp.EOS], "x=y")
        self.assertEqual(text, "x=y")
        self.assertAlmostEqual(confidence, 1/(1+9*np.exp(-7)), places=5)

    @unittest.skipUnless(os.environ.get("FASTIMR_SPATIAL_DIR"), "requires exported spatial base")
    def test_exported_reader(self):
        reader = Reader("spatial")
        data = Path(__file__).parent / "data"
        result, blank = reader.recognize_many([data / "display-3.png", Image.new("L", (30, 30), 255)])
        self.assertIsNone(blank)
        self.assertIn(r"\sum", result.latex)
        self.assertIn(r"\frac", result.latex)
        self.assertTrue(0 < result.confidence <= 1)
