import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fastimr import BookReader, _book_layers, _notation, _print


def examples(chars="AB"):
    for size in range(24, 40):
        for label in chars:
            image = Image.new("L", (54, 54), 255)
            ImageDraw.Draw(image).text((4, 4), label, font=ImageFont.load_default(size=size),
                                       fill=0, anchor="lt")
            yield image, label


class BookLayerTests(unittest.TestCase):
    def test_book_recovers_a_thick_bridge_only_with_two_matched_halves(self):
        book = BookReader(examples("dx"), layers="output")
        # A thick connection between a tall stem and a short letter.
        ink = np.zeros((24, 32), np.uint8)
        ink[:23, :15] = ink[7:23, 17:] = ink[16:22, 14:19] = 255
        whole = (0, 0, 32, 23)
        cuts = list(_book_layers._touching(ink, whole))
        self.assertTrue(cuts)
        self.assertFalse(list(_book_layers._touching(np.full_like(ink, 255), whole)))

        def score(label):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(label)] = 1.
            return row, np.zeros(2)

        for confirm, expected in ((True, True), (False, False)):
            views = {(whole,): {2, 4}}
            data = {whole: score(_notation.OTHER)}
            matches = {}
            for u, v in cuts:
                data[u], data[v] = score("d"), score("x")
                matches[u] = "d", .93
                if confirm:
                    matches[v] = "x", .92
            with patch.object(book, "_adapt", return_value=matches):
                book._layers.output = np.zeros((2, len(_print.LABELS)))
                book._layers.recover_pairs(book, ink, views, data)
            self.assertIn((whole,), views)
            self.assertEqual(len(views), 2 if expected else 1)
            for candidate, votes in views.items():
                self.assertEqual(votes, {2, 4})
                if candidate != (whole,):
                    self.assertIn(candidate, cuts)

    def test_pair_recovery_checks_positions_and_does_not_make_words(self):
        a = (1, 2, 20, 32)
        b = (20, 11, 40, 32)
        shifted = (20, 18, 35, 40)
        self.assertTrue(_book_layers._pair("d", "x", a, b))
        self.assertTrue(_book_layers._pair("2", "x", a, b))
        self.assertTrue(_book_layers._pair("x", "n", a, shifted))
        self.assertFalse(_book_layers._pair("x", "n", a, b))
        self.assertFalse(_book_layers._pair("i", "s", a, b))

    def test_ridge_uses_the_same_regularized_fit_for_few_or_many_examples(self):
        rng = np.random.default_rng(42)
        for rows, cols in ((4, 8), (8, 8), (25, 4)):
            with self.subTest(rows=rows, cols=cols):
                x = rng.normal(size=(rows, cols)).astype(np.float32)
                targets = rng.normal(size=(rows, 3)).astype(np.float32)
                expected = np.linalg.solve(x.T @ x + .5*np.eye(cols), x.T @ targets)
                weights = _book_layers._ridge(x, targets, .5)
                np.testing.assert_allclose(weights, expected, atol=1e-5)
                self.assertEqual(weights.dtype, np.float32)

    def test_input_restores_only_toward_clear_originals_of_the_same_label(self):
        x = np.array([[1., 1., 0.], [1., .5, 0.], [1., .5, 1.]], np.float32)
        p = np.array([[1., 0.], [.25, .75], [0., 1.]], np.float32)
        y = np.array([0, 0, 1])
        original = np.array([True, True, True])
        weights = _book_layers._input(x, y, p, original)
        restored = x[1] + x[1] @ weights
        self.assertGreater(restored[1], x[1, 1])
        self.assertEqual(restored[2], 0.)
        original[0] = False
        self.assertIsNone(_book_layers._input(x, y, p, original))

    def test_output_learns_opposite_corrections_in_different_books(self):
        f = np.eye(2, dtype=np.float32)
        p = np.array([[.4, .6], [.75, .25]], np.float32)
        first = _book_layers._output(f, [0, 1], p)
        second = _book_layers._output(f, [1, 0], p)
        self.assertEqual((f @ first).argmax(1).tolist(), [0, 1])
        self.assertEqual((f @ second).argmax(1).tolist(), [1, 0])
        self.assertTrue(np.allclose(first.sum(1), 0, atol=1e-6))

    def test_output_keeps_the_whole_vocabulary_and_limits_any_one_correction(self):
        layers = BookReader(examples(), layers="output")._layers
        layers.output = np.array([[200., -400., 0.]], np.float32)
        scores = np.array([.1, .2, .7], np.float32)
        box = (0, 0, 12, 12)
        data = {box: (scores, np.array([9.], np.float32))}
        base, adjusted = layers._predict(None, None, [box], data)
        np.testing.assert_array_equal(base[0], scores)
        target = scores * np.exp([3., -3., 0.])
        np.testing.assert_allclose(adjusted[0], target/target.sum(), rtol=1e-6)
        self.assertTrue((adjusted > 0).all())

    def test_book_fits_are_independent_and_leave_the_print_network_unchanged(self):
        model = _print.GlyphModel()
        ink = np.eye(21, dtype=np.uint8)*255
        before = model.predict([ink])
        crops = list(examples())
        readers = {mode: BookReader(crops, layers=mode)
                   for mode in ("both", "input", "output", "off")}
        combined = readers["both"]._layers
        self.assertIsNone(readers["off"]._layers.input)
        self.assertIsNone(readers["off"]._layers.output)
        self.assertIsNone(readers["input"]._layers.output)
        self.assertIsNone(readers["output"]._layers.input)
        np.testing.assert_array_equal(combined.input, readers["input"]._layers.input)
        np.testing.assert_array_equal(combined.output, readers["output"]._layers.output)
        other = BookReader(examples("Tz"))
        self.assertFalse(np.shares_memory(combined.output, other._layers.output))
        self.assertFalse(np.allclose(combined.output, other._layers.output))
        summary = json.loads(json.dumps(readers["both"].adaptation, allow_nan=False))
        self.assertEqual(summary["input"], combined.input is not None)
        self.assertTrue(summary["output"])
        self.assertEqual(summary["class_count"], 2)
        self.assertGreaterEqual(summary["glyph_count"], 24)
        self.assertLessEqual(summary["glyph_count"], len(crops))
        for old, current in zip(before, model.predict([ink]), strict=True):
            np.testing.assert_array_equal(old, current)

    def test_too_few_reviews_and_duplicates_do_not_train_layers(self):
        a, b = list(examples())[:2]
        book = BookReader([a, b]*16)
        self.assertEqual(book.adaptation, dict(input=False, output=False, glyph_count=2, class_count=2))
        with self.assertRaisesRegex(ValueError, "layers"):
            BookReader([a, b], layers="unknown")
        # Contradictory samples have no training vote, in either order.
        for labels in ([1, 2, 1, 3], [2, 1, 2, 3]):
            pixels = np.array([[0], [0], [0], [1]], np.float32)
            self.assertEqual(_book_layers._distinct(pixels, labels).tolist(), [3])

    def test_only_ambiguous_symbols_are_rechecked_and_require_visual_support(self):
        layers = BookReader(examples())._layers

        def prediction(c, score):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(c)] = score
            row[_print.LABELS.index("B")] = 1-score
            return row
        left, right = (0, 0, 10, 12), (12, 0, 22, 12)
        data = {left: (prediction("A", .998), None), right: (prediction("A", .6), None)}
        scores = np.stack([prediction("A", .02)])
        matches = {}
        with patch.object(layers, "_predict", return_value=(scores, scores)) as predict:
            for label in ("A", "B"):
                evidence = {right: (label, .83, .08, .5, .3)}
                layers.refine(None, None, data, matches, evidence)
                self.assertEqual(predict.call_args.args[2], [right])
                self.assertEqual(matches, {} if label == "A" else {right: ("B", .83)})

    def test_preserve_case_when_normalizing_size_erases_the_difference(self):
        layers = BookReader(examples(), layers="output")._layers
        box = (4, 7, 16, 29)
        s, capital = map(_print.LABELS.index, ("s", "S"))
        row = np.zeros(len(_print.LABELS))
        row[s], row[capital] = .94, .06
        data = {box: (row, None)}
        for strength, count, keep in ((.91, 1, False), (.99, 1, True), (.91, 0, True)):
            with self.subTest(strength=strength, count=count):
                layers.counts[s] = count
                matches = {box: ("S", strength)}
                evidence = {box: ("S", strength, .08, .63, .51)}
                with patch.object(layers, "_predict", return_value=(row[None], row[None])):
                    layers.refine(None, None, data, matches, evidence)
                self.assertEqual(box in matches, keep)
