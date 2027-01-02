import json
import unittest

from PIL import Image, ImageDraw, ImageFont

from fastimr import BookReader
from fastimr import _book, _notation
from fastimr._proportions import Proportions, short_base


def print_crop(base, digit, *, raised=False, primes=0):
    image = Image.new("L", (84, 48), 255)
    pen = ImageDraw.Draw(image)
    pen.text((3, 10), base, anchor="lt", fill=0, font=ImageFont.load_default(size=32))
    left = 32
    for _ in range(primes):
        pen.polygon([(left, 13), (left+4, 3), (left+7, 3), (left+2, 13)], fill=0)
        left += 11
    pen.text((left, 1 if raised else 24), digit, anchor="lt", fill=0, font=ImageFont.load_default(size=18))
    return image


class BookTests(unittest.TestCase):
    def test_a_damaged_function_name_must_preserve_the_other_tokens(self):
        self.assertTrue(_book._lost_function(r"f(z)=1in\gamma f_{n}(z)", r"f(z)=\lim f_{n}(z)"))
        self.assertTrue(_book._lost_function(r"\xi=\cos\varphi\infty s\lambda,", r"\xi=\cos\varphi\cos\lambda,"))
        for adapted in (r"g(z)=1in\gamma f_{n}(z)", r"f(z)=1in\gamma f_{m}(z)",
                        r"f(z)=1+in f_{n}(z)", r"f(z)=\lim f_{n}(z)"):
            self.assertFalse(_book._lost_function(adapted, r"f(z)=\lim f_{n}(z)"))

    def setUp(self):
        self.examples = [(print_crop("A", "1"), "A_{1}"), (print_crop("B", "2"), "B_{2}")]
        self.reader = BookReader(self.examples)

    def test_combine_independent_examples_with_new_indices_and_primes(self):
        for char, digit in (("A", "2"), ("B", "1")):
            for n in (0, 1, 2):
                with self.subTest(base=char, primes=n):
                    text, strength = self.reader.recognize(print_crop(char, digit, primes=n))
                    self.assertEqual(text, char + "'"*n + "_{" + digit + "}")
                    self.assertTrue(0 < strength <= 1)

    def test_abstain_on_unknown_ink_and_changed_layout(self):
        self.assertIsNone(self.reader.recognize(Image.new("L", (24, 21), 255)))
        self.assertIsNone(self.reader.recognize(print_crop("X", "1")))
        self.assertIsNone(self.reader.recognize(print_crop("A", "1", raised=True)))
        invalid = print_crop("A", "1")
        ImageDraw.Draw(invalid).rectangle((67, 1, 70, 38), fill=0)
        self.assertIsNone(self.reader.recognize(invalid))

    def test_single_familiar_glyph_cannot_claim_an_expression(self):
        self.assertFalse(self.reader._supports(["D", "7", "n"], ["", "_", "_"], [1.]*3, {0}))
        self.assertFalse(self.reader._supports(["D", "1"], ["", "_"], [1., 1.], {1}))
        self.assertTrue(self.reader._supports(["D", "1"], ["", "_"], [1., 1.], {0, 1}))

    def test_smaller_book_glyphs_keep_their_shapes(self):
        import numpy as np
        ink = np.full((32, 19), 245, dtype=np.uint8)
        adapted = _book._small(ink)
        self.assertEqual(adapted.shape, (13, 8))
        self.assertIsNone(_book._small(ink[:8]))

    def test_duplicates_and_scaled_copies_are_not_independent_stroke_matches(self):
        def glyph(c, size=34):
            image = Image.new("L", (54, 54), 255)
            ImageDraw.Draw(image).text((4, 4), c, font=ImageFont.load_default(size=size), fill=0, anchor="lt")
            return image, c

        ink = next(_book._align(*glyph("A")))[-1]
        for sizes, expected in [([34]*3, False), ([34, 35, 36], True)]:
            reader = BookReader([glyph("A", size) for size in sizes] + [glyph("H")])
            _, features = reader.reader.model.predict([ink])
            self.assertEqual(reader._consistent_ink(ink, features[0], "A"), expected)
            self.assertFalse(reader._consistent_ink(ink, features[0], "H"))

    def test_book_measures_only_original_reviewed_pairs(self):
        examples = [(print_crop(base, "1", raised=raised), base + role + "{1}")
                    for base in "ABCD" for role, raised in (("_", False), ("^", True))]
        reader = BookReader(examples + examples[:2])
        summary = json.loads(json.dumps(reader.proportions, allow_nan=False))
        low, high = summary["subscript"], summary["superscript"]
        self.assertEqual((low["count"], high["count"]), (4, 4))
        self.assertIn("capital/digit", low["by_shape"])
        self.assertAlmostEqual(low["height_ratio"], 13/23)
        self.assertAlmostEqual(low["script_scale"], 13/23)
        self.assertEqual(summary["normal"]["glyph_count"], 8)
        self.assertEqual(low["glyph_count"], 4)
        self.assertEqual(high["glyph_fraction"], .25)
        self.assertAlmostEqual(sum(row["glyph_fraction"] for row in summary.values()), 1.)
        self.assertGreater(len(reader.samples), len(BookReader(examples + examples[:2],
                                                               use_proportions=False).samples))
        self.assertLess(high["center_offset"], 0)
        self.assertGreater(low["center_offset"], 0)
        self.assertEqual(high["width_ratio"], low["width_ratio"])
        self.assertFalse(BookReader(examples, use_proportions=False).proportions)
        self.assertFalse(self.reader.proportions["subscript"]["by_shape"])

    def test_relative_measurements_are_scale_and_position_invariant(self):
        anchor, digit = (1, 2, 21, 32), (23, 23, 33, 41)
        source = (["A", "1"], ["", "_"], [anchor, digit])
        # A less representative crop should not move the median.
        layout = Proportions([source]*4 + [(["B", "2"], ["", "_"], [anchor, (22, 6, 40, 50)])])
        self.assertEqual(layout.match("C", "3", anchor, digit), "_")
        resized = [tuple(3*value+2 for value in box) for box in (anchor, digit)]
        self.assertEqual(layout.match("C", "3", *resized), "_")
        self.assertEqual(layout.summary["subscript"]["height_ratio"], .6)
        self.assertIsNone(layout.match("x", "3", anchor, digit))
        self.assertIsNone(layout.match("C", "3", anchor, (22, 2, 40, 32)))
        self.assertIsNone(layout.match("C", "3", anchor, (22, 0, 32, 18)))
        self.assertIsNone(Proportions([source]*3).match("C", "3", anchor, digit))

    def test_script_size_can_use_a_shared_full_size_reference(self):
        body = (["S", "x"], ["", ""], [(0, 0, 20, 30), (22, 9, 36, 30)])
        index = (["S", "i"], ["", "_"], [(0, 0, 21, 30), (22, 18, 30, 39)])
        anchor, low = (2, 2, 21, 23), (25, 11, 34, 32)
        layout = Proportions([body, index]*4)
        self.assertTrue(layout.script_size("a", "i", anchor, low))
        self.assertFalse(Proportions([index]*4).script_size("a", "i", anchor, low))
        self.assertFalse(layout.script_size("a", "i", anchor, (25, 2, 34, 23)))
        self.assertFalse(layout.script_size("a", "i", anchor, (25, 18, 34, 32)))
        self.assertIsNone(layout.match("a", "i", anchor, low))

    def test_repeated_or_inconsistent_measurements_do_not_vote(self):
        anchor = (2, 1, 21, 31)
        one_line = (["A", "1", "B", "2"]*3, ["", "_"]*6,
                    [anchor, (22, 20, 33, 39)]*6)
        self.assertFalse(Proportions([one_line]).summary["subscript"]["by_shape"])
        scattered = [(["A", "1"], ["", "_"], [anchor, (22, 16, 32, stop)])
                     for stop in (26, 27, 38, 39)]
        self.assertFalse(Proportions(scattered).summary["subscript"]["by_shape"])

    def test_long_series_cannot_outvote_independent_book_crops(self):
        body = (2, 1, 21, 31)
        series = (["A", "1"]*8, ["", "_"]*8, [body, (22, 14, 32, 38)]*8)
        ordinary = (["B", "2"], ["", "_"], [body, (23, 21, 32, 39)])
        layout = Proportions([series, ordinary, ordinary, ordinary])
        low = layout.summary["subscript"]
        self.assertEqual(low["glyph_count"], 11)
        self.assertEqual(low["by_shape"]["capital/digit"]["count"], 4)
        self.assertAlmostEqual(layout.scale, .6)
        # A figure nearly as tall as a lowercase x is not a measure of
        # the reduction in point size, even if its baseline is lower.
        mixed = (["x", "2"], ["", "_"], [body, (23, 21, 32, 39)])
        self.assertIsNone(Proportions([mixed]*4).scale)

    def test_coefficient_measures_script_reduction_relative_to_lowercase(self):
        normal = (["2", "x"], ["", ""], [(1, 2, 20, 32), (22, 12, 38, 32)])
        raised = (["x", "2"], ["", "^"], [(1, 12, 17, 32), (19, 1, 30, 19)])
        layout = Proportions([normal, raised]*4)
        high = layout.summary["superscript"]
        self.assertAlmostEqual(high["height_ratio"], .9)
        self.assertAlmostEqual(high["script_scale"], .6)
        self.assertAlmostEqual(layout.scale, .6)
        self.assertIsNone(Proportions([raised]*4).scale)

    def test_measured_baseline_protects_ordinary_letters(self):
        boxes = [(2, 2, 13, 33), (16, 11, 32, 36)]
        labels = ["i", "s"]
        self.assertEqual(_notation.roles(labels, boxes, 2, 34), ["", "_"])
        normal = Proportions([(labels, ["", ""], boxes)]*5)
        self.assertEqual(_notation.roles(labels, boxes, 2, 34, layout=normal), ["", ""])
        self.assertFalse(_notation.compose(labels, ["", ""], boxes, 2, 34))
        self.assertEqual(_notation.roles(labels, boxes, 2, 34, layout=Proportions([])), ["", "_"])

    def test_baseline_scatter_must_not_erase_a_low_resolution_index(self):
        body = [(["D", "n"], ["", ""], [(0, 0, 23, 29), (24, 9+y, 41, 29+y)])
                for y in (-2, -2, 0, 2, 2)]
        sub = (["D", "n"], ["", "_"], [(0, 0, 27, 31), (28, 23, 44, 38)])
        layout = Proportions(body + [sub]*5)
        boxes = [(0, 0, 15, 13), (15, 7, 25, 15)]
        self.assertIsNone(layout.match("B", "n", *boxes))
        self.assertEqual(_notation.roles(["B", "n"], boxes, 0, 15, layout=layout), ["", "_"])
        self.assertEqual(layout.match("B", "n", boxes[0], (15, 4, 25, 13)), "")

    def test_book_type_size_can_resolve_case_only_with_a_displaced_index(self):
        body = (2, 10, 20, 30)
        small = (22, 23, 31, 38)
        layout = Proportions([(["s", "1"], ["", "_"], [body, small]),
                              (["S", "2"], ["", "_"], [(2, 0, 20, 30), small])] * 5)
        self.assertFalse(short_base(None, "_", "3", body, small))
        self.assertTrue(short_base(layout, "_", "3", body, small))
        for box in [(22, 15, 31, 30), (34, 23, 43, 38), (22, 28, 31, 38)]:
            self.assertFalse(short_base(layout, "_", "3", body, box))
        self.assertFalse(short_base(layout, "^", "3", body, small))

    def test_position_can_support_a_confident_new_index_only_with_a_known_base(self):
        labels, levels = ["K", "8"], ["", "_"]
        self.assertTrue(self.reader._supports(labels, levels, [.94, .98], {0}, {1}))
        self.assertFalse(self.reader._supports(labels, levels, [.94, .76], {0}, {1}))
        self.assertFalse(self.reader._supports(labels, levels, [.98, .98], set(), {0, 1}))
        self.assertFalse(self.reader._supports(labels, ["", ""], [.98, .98], {0}, {1}))

    def test_book_script_size_checks_direction_and_separation(self):
        body = (2, 1, 21, 31)
        sub = (22, 21, 32, 39)
        examples = [(["A", "1"], ["", "_"], [body, sub])]*4
        layout = Proportions(examples)
        self.assertTrue(layout.script_size("B", "2", body, sub))
        self.assertFalse(layout.script_size("B", "2", body, (22, -4, 32, 14)))
        self.assertFalse(layout.script_size("B", "2", body, (22, 8, 32, 39)))
        self.assertFalse(layout.script_size("B", "2", body, (40, 21, 50, 39)))
        self.assertFalse(Proportions(examples[:3]).script_size("B", "2", body, sub))

    def test_weak_index_needs_independent_base_and_matching_type_size(self):
        body, sub = (2, 1, 21, 31), (22, 21, 32, 39)
        self.reader._layout = Proportions([(["A", "1"], ["", "_"], [body, sub])]*4)
        for original, score, known, final in [("Z", .69, True, "2"), ("Z", .99, True, "Z"),
                                               ("Z", .69, False, "Z"), ("+", .69, True, "+"),
                                               ("'", .69, True, "'")]:
            labels = ["B", original]
            matched = {0} if known else set()
            self.reader._confirm_pairs(labels, [.98, score], [body, sub], matched,
                                       {body: ("B", .82), sub: ("2", .83)})
            self.assertEqual(labels, ["B", final])
            self.assertEqual(1 in matched, final == "2")

    def test_changed_digit_needs_a_measured_position_and_a_known_base(self):
        body, sub = (2, 1, 21, 31), (22, 21, 32, 39)
        lower = (22, 28, 32, 46)
        layout = Proportions([(["A", "1"], ["", "_"], [body, sub])]*4)
        self.reader._layout = layout
        self.assertTrue(layout.script_size("B", "0", body, lower))
        self.assertIsNone(layout.match("B", "0", body, lower))
        for box, score, known, final in [(sub, .70, True, "0"), (lower, .70, True, "9"),
                                         (sub, .98, True, "9"), (sub, .70, False, "9")]:
            with self.subTest(box=box, score=score, known=known):
                labels = ["B", "9"]
                matched = {0} if known else set()
                self.reader._confirm_pairs(labels, [.98, score], [body, box], matched,
                                           {body: ("B", .82), box: ("0", .845)})
                self.assertEqual(labels, ["B", final])
                self.assertEqual(1 in matched, final == "0")

    def test_uncertain_base_needs_an_independently_matched_index(self):
        body, sub = (2, 1, 21, 31), (22, 21, 32, 39)
        self.reader._layout = Proportions([(["A", "1"], ["", "_"], [body, sub])]*4)
        for box, known, expected in [(sub, True, True), (sub, False, False),
                                      ((22, 28, 32, 46), True, False)]:
            with self.subTest(box=box, known=known):
                matched = {1} if known else set()
                self.reader._confirm_pairs(["B", "2"], [.99, .95], [body, box], matched,
                                           {body: ("B", .77), box: ("2", .81)})
                self.assertEqual(0 in matched, expected)

    def test_cut_index_requires_contact_and_a_clear_margin(self):
        import numpy as np
        from fastimr import _book
        ink = np.zeros((25, 16), np.uint8)
        ink[:14, :11] = 225
        ink[:, 9:13] = 255
        pieces = list(_book._partial(ink))
        self.assertEqual([piece.shape[0] for piece in pieces], [18, 20, 22])
        self.assertEqual(list(_book._partial(ink[:6])), [])
        # At a clipped edge the competing intact samples still have a vote.
        self.reader.partial = np.eye(2)
        self.reader.partial_ids = np.array([0, 1])
        full = np.full(len(self.reader.ids), .7)
        self.assertTrue(self.reader._edge_match([.96, .65], full))
        full[:] = .93
        self.assertIsNone(self.reader._edge_match([.96, .65], full))

    def test_conflicting_labels_cannot_vote_for_themselves(self):
        ambiguous = BookReader(self.examples + [(print_crop("A", "1"), "K_{1}")])
        self.assertIsNone(ambiguous.recognize(print_crop("A", "2")))

    def test_reject_misalignment(self):
        for invalid in ("ABC", "A_{1}=A_{1}", "A^{1}"):
            with self.assertRaises(ValueError):
                BookReader([(print_crop("A", "1"), invalid)])
        with self.assertRaises(ValueError):
            BookReader([])

    def test_single_letters_and_mixed_references(self):
        from fastimr import _book
        a = print_crop("A", "1").crop((0, 0, 31, 48))
        b = print_crop("B", "2").crop((0, 0, 31, 48))
        reader = BookReader([(a, "A"), (b, "B"), (print_crop("B", "2"), "B_{2}")])
        self.assertEqual(reader.recognize(print_crop("A", "2"))[0], "A_{2}")
        labels, roles = _book._tokens(r"\mathcal{C}_{i}^{p_{1}}\to\Delta^{\ast}")
        self.assertEqual(labels, [r"\mathcal{C}", "i", "p", "1", r"\rightarrow", r"\Delta", r"\ast"])
        self.assertEqual(roles, ["", "_", "^", "^_", "", "", "^"])
        self.assertEqual(_book._tokens("e^{-(x^{2}+y^{2})}"),
                         (list("e-(x2+y2)"), ["", "^", "^", "^", "^^", "^", "^", "^^", "^"]))

    def test_invalid_reviews_never_supply_commands(self):
        from fastimr import _book
        for text in ["", "A_1", "A_{1}_{i}", "A^{x}^{y}", "A_{}", "A_{x", "A_{{b}}",
                     r"\input{file}", r"\unknown", "a"*513, "A_{b_{c_{d}}}", "A_{1}}"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                _book._tokens(text)
        with self.assertRaises(ValueError):
            BookReader([(print_crop("A", "1"), "A"), *self.examples])

    def test_book_fitting_does_not_change_default_reader(self):
        from fastimr import Reader
        image = print_crop("B", "2")
        core = Reader()
        before = core.recognize(image)
        adapted = BookReader([(image, "K_{2}"), self.examples[0]])
        self.assertEqual(adapted.recognize(image)[0], "K_{2}")
        result = core.recognize(image, book=adapted)
        self.assertEqual(result.latex, "K_{2}")
        self.assertGreaterEqual(result.math_score, .90)
        self.assertEqual(core.recognize(image, book=self.reader).latex, "B_{2}")
        self.assertEqual(core.recognize(image), before)
        with self.assertRaises(ValueError):
            Reader("script").recognize_many([], book=self.reader)
