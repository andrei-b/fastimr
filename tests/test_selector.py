from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw

from fastimr import _line, _selector, Reader


DATA = Path(__file__).parent / "data"
MODELS = Path(_line.__file__).parent / "models"


class SelectorTests(unittest.TestCase):
    def test_invalid_views_cannot_win(self):
        for kind in ("wide", "display"):
            rank = _selector.Selector(MODELS / f"{kind}-selector.json")
            self.assertIsNone(rank.choose([None] * 5))
            candidate = ("x+1", .93, .88, 3, 1)
            self.assertEqual(rank.choose([None, candidate, None]), ("x+1", .93))

    def test_returns_a_complete_hypothesis_with_its_own_confidence(self):
        rank = _selector.Selector(MODELS / "wide-selector.json")
        a = ("a+b=c", .998, .99, 5, 0)
        b = ("a-b=c", .89, .6, 5, 2)
        self.assertEqual(rank.choose([b, a, None, a, a]), a[:2])

    def test_recovering_rejected_fragment_requires_agreement(self):
        selector = _selector.Selector(MODELS / "display-selector.json")
        a = ("n", .99, .99, 1, 0)
        self.assertIsNone(selector.choose([None, a, None, a, None], fragment=True))
        self.assertEqual(selector.choose([None, a, a, a, None], fragment=True), a[:2])

    def test_alternate_scales_use_original_ink(self):
        image = Image.new("L", (90, 43), 255)
        ImageDraw.Draw(image).ellipse((3, 2, 85, 40), outline=0, width=3)
        crop = _line.Crop.make(image, 28)
        heights = []

        class FakeReader:
            def read(self, images, **kwargs):
                heights.extend(np.count_nonzero(im[0].max(axis=1)) for im in images)
                return [None] * len(images)

        self.assertEqual(_selector.candidates(FakeReader(), [crop]), [[None]*5])
        self.assertEqual(heights, [28, 26, 24, 22, 20])

    def test_mixed_batch_matches_individual_calls(self):
        paths = [DATA / "wide-fractions.png", DATA / "line-1.png"] * 2
        reader = Reader("display")
        self.assertEqual(reader.recognize_many(paths), [reader.recognize(path) for path in paths])
