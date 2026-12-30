"""Small geometry and routing regressions without an external spatial base."""
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from fastimr import Reader, _regions as regions, _spatial as sp


def read(image, decode):
    return regions.recursive(image, decode, Mock(), sp.complete, lambda crop: None)


def chain(n, width=70):
    """Two detached bands with a full-width fraction rule in each term."""
    image = Image.new("L", (n*width+(n-1)*32, 54), 255)
    draw = ImageDraw.Draw(image)
    for i in range(n):
        x = i*(width+32)
        draw.rectangle((x+5, 3, x+width-6, 18), fill=0)
        draw.rectangle((x, 26, x+width-1, 28), fill=0)
        draw.rectangle((x+7, 37, x+width-8, 50), fill=0)
        if i:
            for y in (23, 31):
                draw.line((x-25, y, x-7, y), fill=0, width=2)
    return image


class RegionTests(unittest.TestCase):
    def test_adjacent_horizontal_rules_are_independent(self):
        image = chain(2, 220)
        self.assertIsNone(regions.fraction(np.asarray(image) < 180))
        _, left, op, right, _ = regions.windows(image)
        self.assertEqual(op, "=")
        for part in (left, right):
            self.assertEqual(regions.windows(part)[0], r"\frac{")

    def test_operators_are_isolated_and_centered(self):
        ink = np.zeros((40, 16), bool)
        ink[3:5] = ink[9:11] = True
        self.assertIsNone(regions.operator(ink))
        self.assertEqual(regions.operator(np.roll(ink, 13, axis=0)), "=")
        ink[:] = False
        ink[19:21] = ink[12:28, 7:9] = True
        self.assertEqual(regions.operator(ink), "+")
        ink[27:29] = True
        self.assertEqual(regions.operator(ink), "\\pm ")

    def test_recursive_reconstruction(self):
        image = chain(2)
        # The global result omitted a fraction. The left crop itself needs
        # two more windows. Only the complete reassembly may replace it.
        decode = Mock(side_effect=[("x=y", .96), None, ("a", .89), ("b", .91),
                                   (r"\frac{c}{d}", .95)])
        self.assertEqual(read(image, decode), (r"\frac{a}{b}=\frac{c}{d}", .89))
        self.assertEqual(decode.call_count, 5)

    def test_failed_or_unbalanced_child_preserves_parent(self):
        answer = ("x=y", .95)
        for child in (None, ("X", .4), ("(a", .98), ("a+", .99)):
            decode = Mock(side_effect=[answer, (r"\frac{a}{b}", .95), child, None])
            self.assertEqual(read(chain(2), decode), answer)

    def test_no_retry_on_structurally_complete_prediction(self):
        answer = (r"\frac{x}{y}=\frac{a}{b}", .99)
        decode = Mock(return_value=answer)
        self.assertEqual(read(chain(2), decode), answer)
        decode.assert_called_once()

    def test_budget_and_no_partial_wide_answer(self):
        image = chain(20)
        decode = Mock(return_value=None)
        self.assertIsNone(read(image, decode))
        self.assertLessEqual(decode.call_count, 11)
        self.assertIs(decode.call_args.args[0], image)

    def test_digit_windows_preserve_repeated_digits(self):
        im = Image.new("L", (28, 12), 255)
        draw = ImageDraw.Draw(im)
        for x in (0, 7, 14, 21):
            draw.rectangle((x, 0, x+4, 11), fill=0)
        model = Mock()
        model.read.side_effect = [[(n, .95)]*6 for n in "4244"]
        self.assertEqual(regions.cell(model, im), ("4244", .95))

    def test_grid_requires_every_cell(self):
        mask = np.zeros((70, 100), bool)
        mask[:, 2] = mask[:, 97] = True
        mask[5:25, 12:31] = mask[5:25, 58:76] = mask[44:63, 12:31] = True
        self.assertIsNone(regions.grid(mask))
        mask[44:63, 58:76] = True
        self.assertEqual(len(regions.grid(mask)), 1)
        body = r"\begin{array}{c c}a&b\\c&d\end{array}"
        self.assertEqual(regions.array_body(body, 2, 2), r"a&b\\c&d")
        self.assertIsNone(regions.array_body(body, 3, 2))
        self.assertIsNone(regions.array_body(body.replace("c&d", "c&"), 2, 2))

    def test_compatibility_mode(self):
        with self.assertRaises(ValueError):
            Reader("inline", single_pass=True)
        reader = sp.SpatialReader.__new__(sp.SpatialReader)
        reader.single_pass = True
        reader.recognize = Mock(return_value=("x", .9))
        self.assertEqual(reader.read([chain(3)]), [("x", .9)])
        reader.recognize.assert_called_once()
