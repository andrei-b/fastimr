from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fastimr import Reader, _display, _print, _print_fields as geometry, _print_layout as layout


def fraction(*, raised=False, negative=False, gap=4, complete=True):
    """Keep the ink identical while changing the height of the rule."""
    image = Image.new("L", (128, 96), 255)
    pen = ImageDraw.Draw(image)
    pen.text((5, 44), "a", anchor="lt", fill=0, font=ImageFont.load_default(size=36))
    axis = 29 if raised else 55
    if negative:
        pen.rectangle((24, axis-1, 52, axis+1), fill=0)
    left = 53+gap if negative else 25
    pen.rectangle((left, axis-1, left+32, axis+1), fill=0)
    font = ImageFont.load_default(size=24)
    pen.text((left+10, axis-24), "2", anchor="lt", fill=0, font=font)
    if complete:
        pen.text((left+10, axis+5), "3", anchor="lt", fill=0, font=font)
    return image


def radical(*, noise=False, vee=False):
    image = Image.new("L", (140, 58), 255)
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=34)
    pen.text((6, 18), "y", font=font, anchor="lt", fill=0)
    pen.rectangle((34, 25, 55, 27), fill=0)
    pen.rectangle((34, 32, 55, 34), fill=0)
    hook = [(60, 5), (75, 47)] if vee else [(60, 23), (66, 19), (75, 47)]
    pen.line(hook + [(92, 5)], fill=0, width=3)
    pen.rectangle((96, 5, 120, 7), fill=0)
    pen.text((99, 20), "2", font=font, anchor="lt", fill=0)
    if noise:
        for x in (4, 45, 91):
            pen.rectangle((x, 56, x+5, 57), fill=0)
    return image


class PrintedLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader("display")

    def test_fraction_axis_determines_script_even_next_to_a_minus(self):
        for gap in (1, 4, 9):
            with self.subTest(gap=gap):
                crops = [fraction(raised=up, negative=neg, gap=gap)
                         for up in (False, True) for neg in (False, True)]
                answers = self.reader.recognize_many(crops)
                self.assertEqual([r.latex if r else None for r in answers], [
                    r"a\frac{2}{3}", r"a-\frac{2}{3}", r"a^{\frac{2}{3}}", r"a^{-\frac{2}{3}}"])

    def test_inline_keeps_stacked_ink_and_does_not_claim_a_book_match(self):
        crops = [radical(), radical(noise=True), fraction(raised=True, negative=True)]
        answers = Reader("inline").recognize_many(crops)
        self.assertEqual([r.latex if r else None for r in answers],
                         [r"y=\sqrt{2}", r"y=\sqrt{2}", r"a^{-\frac{2}{3}}"])
        reader = _print.PrintReader()
        for image in crops:
            self.assertIsNone(reader.read(image, book=object()))
        self.assertIsNone(layout.inline(255-np.asarray(radical(vee=True)), reader))

    def test_book_can_resolve_a_competing_letter_in_a_display_field(self):
        ink = np.zeros((30, 18), dtype=np.uint8)
        ink[1:29, 4:15] = 255
        reader = _print.PrintReader()
        for shared, similarity, agreement, expected in (
                (.8, .93, False, r"\chi"), (.8, .87, False, r"\gamma"),
                (.96, .91, False, r"\gamma"), (.96, .91, True, r"\chi"),
                (.98, .94, True, r"\gamma")):
            def predict(samples):
                scores = np.zeros((len(samples), len(_print.LABELS)))
                scores[:, _print.LABELS.index(r"\gamma")] = shared
                scores[:, _print.LABELS.index(r"\chi")] = 1-shared
                return scores, np.zeros((len(samples), 1))

            def adapt(image, data, uncertain):
                return {box: (r"\chi", similarity) for box in data}

            with patch.object(reader.model, "predict", predict):
                book = SimpleNamespace(_layout=None, _adapt=adapt, _consistent_ink=lambda *args: agreement)
                atom, = layout._literal(ink, 0, 0, reader, book=book)
                self.assertEqual(atom.text, expected)

    def test_display_receives_book_only_for_the_current_batch(self):
        crop = fraction(raised=True, negative=True)
        book = SimpleNamespace(_layout=None, _adapt=lambda *args: {})
        with patch.object(book, "_adapt", wraps=book._adapt) as adapt:
            answer, blank = self.reader.recognize_many([crop, Image.new("L", (32, 32), 255)], book=book)
            self.assertTrue(adapt.called)
            self.assertIsNone(blank)
            adapt.reset_mock()
            self.assertEqual(self.reader.recognize(crop), answer)
            adapt.assert_not_called()

    def test_broken_summation_needs_a_limit_and_both_top_serifs(self):
        image = Image.new("L", (68, 84), 0)
        pen = ImageDraw.Draw(image)
        pen.polygon([(7, 9), (24, 9), (27, 11), (16, 11), (34, 34), (31, 36)], fill=255)
        pen.polygon([(32, 9), (46, 9), (46, 20), (43, 20), (41, 11), (32, 11)], fill=255)
        pen.polygon([(7, 53), (10, 50), (20, 44), (15, 52), (42, 52), (46, 45), (46, 56), (7, 56)], fill=255)
        marks = _display.components(np.asarray(image) > 0)
        self.assertEqual(geometry._broken_sums(marks), set(marks))
        pen.rectangle((20, 62, 29, 77), fill=255)
        marks = _display.components(np.asarray(image) > 0)
        joined = geometry._broken_sums(marks)
        self.assertEqual(len(joined), 2)
        self.assertEqual(next(geometry.split(joined))[0], "sum")
        pen.rectangle((32, 9, 46, 20), fill=0)
        marks = _display.components(np.asarray(image) > 0)
        self.assertEqual(geometry._broken_sums(marks), set(marks))

    def test_single_upper_domain_must_be_near_the_centre_of_a_sum(self):
        image = Image.new("L", (96, 96), 0)
        pen = ImageDraw.Draw(image)
        pen.line([(61, 26), (24, 26), (46, 51), (24, 79), (61, 79)], fill=255, width=4)
        for x, expected in [(35, True), (60, False)]:
            mask = (np.asarray(image) > 0)
            mask[4:19, x:x+14] = True
            marks = set(_display.components(mask))
            mark = max(marks, key=lambda m: m.h)
            answer = geometry._sum(marks, mark)
            self.assertEqual(answer, ([], list(marks-{mark})) if expected else None)

    def test_isolated_dot_does_not_make_a_summation_limit(self):
        image = Image.new("L", (65, 66), 0)
        ImageDraw.Draw(image).line([(52, 3), (10, 3), (34, 25), (10, 48), (52, 48)], fill=255, width=4)
        for size in (4, 11):
            mask = np.array(image) > 0
            mask[53:53+size, 28:35] = True
            marks = set(_display.components(mask))
            mark = max(marks, key=lambda m: m.h)
            self.assertEqual(bool(geometry._sum(marks, mark)), size == 11)

    def test_faded_diagonal_still_requires_a_radical_roof(self):
        image = Image.new("L", (80, 46), 0)
        pen = ImageDraw.Draw(image)
        pen.line([(3, 14), (11, 14), (14, 41), (19, 32)], fill=255, width=3)
        pen.line([(25, 14), (31, 4), (41, 4)], fill=255, width=2)
        pen.rectangle((49, 12, 65, 37), fill=255)
        marks = _display.components(np.asarray(image) > 0)
        self.assertFalse(geometry.stacked(marks))
        pen.rectangle((47, 5, 70, 7), fill=255)
        marks = _display.components(np.asarray(image) > 0)
        self.assertEqual([k for k, _, _ in geometry.split(geometry.prepare(marks))], ["sqrt"])

    def test_summation_can_break_just_above_the_foot(self):
        image = Image.new("L", (60, 98), 0)
        pen = ImageDraw.Draw(image)
        pen.line([(9, 10), (40, 10), (40, 15)], fill=255, width=3)
        pen.line([(10, 10), (32, 32), (19, 44)], fill=255, width=4)
        pen.polygon([(9, 53), (15, 47), (15, 52), (40, 52), (40, 55), (9, 55)], fill=255)
        marks = _display.components(np.asarray(image) > 0)
        self.assertEqual(len(geometry._broken_sums(marks)), 2)
        pen.rectangle((18, 60, 28, 72), fill=255)
        joined = geometry._broken_sums(_display.components(np.asarray(image) > 0))
        self.assertEqual(len(joined), 2)
        self.assertEqual(next(geometry.split(joined))[0], "sum")

    def test_binary_minus_between_an_indexed_power_and_a_sum(self):
        terms = [layout.Atom("x", (0, 31, 21, 51), .99),
                 layout.Atom("i", (23, 45, 31, 62), .99, "_"),
                 layout.Atom("2", (23, 21, 34, 39), .99, "^"),
                 layout.Atom("-", (48, 37, 74, 43), .99, "^"),
                 layout.Atom(r"\sum_{i=1}^{n} ", (93, 18, 126, 65), .99),
                 layout.Atom("y", (137, 31, 159, 60), .99)]
        self.assertEqual(layout._compose(terms), r"x_{i}^{2}-\sum_{i=1}^{n} y")
        terms[3].box = (48, 14, 74, 20)
        self.assertIsNone(layout._compose(terms))

    def test_detached_upper_corner_of_sigma_needs_a_limit(self):
        image = Image.new("L", (70, 90), 0)
        pen = ImageDraw.Draw(image)
        pen.line([(9, 10), (28, 10)], fill=255, width=3)
        pen.line([(34, 10), (47, 10), (47, 19)], fill=255, width=3)
        pen.line([(10, 10), (28, 33), (9, 54), (48, 54)], fill=255, width=4)
        self.assertEqual(len(geometry._broken_sums(_display.components(np.asarray(image) > 0))), 2)
        pen.rectangle((19, 62, 30, 75), fill=255)
        joined = geometry._broken_sums(_display.components(np.asarray(image) > 0))
        self.assertEqual(next(geometry.split(joined))[0], "sum")

    def test_index_past_a_long_rule_follows_the_other_indices(self):
        mask = np.zeros((60, 170), dtype=bool)
        mask[2:21, 65:85] = mask[25:27, 4:148] = True
        for x in (8, 68, 130):
            mask[31:47, x:x+16] = mask[39:52, x+17:x+26] = True
        def below():
            marks = _display.components(mask)
            return geometry.fraction(marks, max(marks, key=lambda m: m.w))[1]
        self.assertEqual(len(below()), 6)
        mask[39:52, 147:156] = False
        mask[30:43, 147:156] = True
        self.assertEqual(len(below()), 5)

    def test_display_rechecks_capitals_and_primes_across_views(self):
        for before, after in ((r"\frac{c}{p}", r"\frac{C}{P}"),
                              (r"\frac{0}{x}", r"\frac{Q}{x}"),
                              (r"y=\frac{x}{y}", r"y'=\frac{x}{y}"),
                              (r"y_{0}=\frac{x_{n}}{h}", r"y_{0}=\frac{x_{0}}{h}")):
            with self.subTest(after=after):
                self.assertTrue(_display._prefer_print((before, .91), after, .998, 3))
                self.assertFalse(_display._prefer_print((before, .91), after, .998, 1))
                self.assertFalse(_display._prefer_print((before, .91), after, .90, 4))
        for before, after in ((r"\sqrt{o}", r"\sqrt{O}"), (r"\frac{x}{y}", r"\frac{x}{z}"),
                              (r"y=\frac{x}{y}", r"y'\frac{x}{y}"), (r"\sqrt{x}", r"\Sqrt{x}"),
                              (r"\frac{x_{n}}{h}", r"\frac{x_{0}}{h}")):
            self.assertFalse(_display._prefer_print((before, .91), after, .999, 4))

    def test_confirm_repeated_bars_only_with_the_same_structure(self):
        guarded = _display._prefer_print
        original = (r"T=L+\frac{LL}{x}", .88)
        accented = r"\bar{T}=L+\frac{L\bar{L}}{x}"
        self.assertTrue(guarded(original, accented, .98, 3))
        self.assertFalse(guarded(original, accented, .98, 2))
        self.assertFalse(guarded(original, accented.replace("=", "+"), .98, 4))
        self.assertFalse(guarded(original, r"T=L+\frac{L\bar{L}}{x}", .98, 4))
        self.assertFalse(guarded((original[0], .96), accented, .98, 4))

    def test_isolated_limit_needs_a_closed_counter_and_several_digit_readings(self):
        ink = np.zeros((18, 9), np.uint8)
        ink[:15, 1:8] = 255
        ink[3:12, 4:6] = 0
        scores = np.zeros((3, len(_print.LABELS)))
        scores[0, _print.LABELS.index("0")] = .98
        reader = SimpleNamespace(model=SimpleNamespace(predict=lambda images: (scores,)))
        self.assertIsNone(layout._limit_zero(ink, reader))
        scores[1, _print.LABELS.index("0")] = .95
        self.assertEqual(layout._limit_zero(ink, reader), .95)
        ink[3:12, 6:] = 0
        self.assertIsNone(layout._limit_zero(ink, reader))

    def test_long_gap_needs_residual_ink_and_both_fraction_operands(self):
        for faded, complete in [(True, True), (False, True), (True, False)]:
            gray = np.full((80, 92), 255, np.uint8)
            gray[40:43, 7:87] = gray[5:30, 12:82] = 0
            gray[40:43, 40:55] = 197 if faded else 255
            if faded:
                gray[40:43, 46:50] = 155
            if complete:
                gray[50:75, 12:82] = 0
            marks = _display.components(gray < 120)
            fixed = geometry.reconnect(gray, marks)
            self.assertEqual(fixed is not None, complete and faded)
            if fixed is not None:
                self.assertTrue((fixed[40:43, 40:55] <= 60).all())
                self.assertTrue((gray[40:43, 40:55] > 120).all())

    def test_skewed_rule_or_independent_minus_depends_on_both_centres(self):
        for top, bottom in [(20, 20), (26, 26), (20, 26), (26, 20)]:
            gray = np.full((80, 110), 255, np.uint8)
            gray[40:42, 4:15] = gray[40:43, 16:96] = 0
            gray[10:30, top:top+60] = gray[50:68, bottom:bottom+60] = 0
            fixed = geometry.reconnect(gray, _display.components(gray < 120))
            self.assertEqual(fixed is not None, top == bottom == 20)

    def test_rule_tip_can_bring_back_the_leftmost_operand(self):
        gray = np.full((80, 110), 255, np.uint8)
        gray[40:42, 4:15] = gray[40:43, 16:96] = 0
        gray[10:30, 2:14] = gray[10:30, 23:95] = gray[50:68, 20:80] = 0
        fixed = geometry.reconnect(gray, _display.components(gray < 120))
        self.assertIsNotNone(fixed)
        parts = list(geometry.split(_display.components(fixed < 120)))
        self.assertEqual([kind for kind, _, _ in parts], ["frac"])
        self.assertEqual(len(parts[0][2][0]), 2)

    def test_broken_plus_is_not_a_fraction_of_two_stems(self):
        mask = np.zeros((44, 50), dtype=bool)
        mask[20:23, 3:47] = mask[5:15, 23:27] = mask[16:39, 23:27] = True
        self.assertFalse(geometry.stacked(_display.components(mask)))
        mask[17:20] = mask[23:26] = False
        self.assertTrue(geometry.stacked(_display.components(mask)))

    def test_function_names_depend_on_x_height_before_a_fraction(self):
        fraction = layout.Atom(r"\frac{2}{3}", (48, 22, 83, 25), 1.)
        for top, expected in [(15, r"\sin"), (5, r"si\Pi")]:
            atoms = [layout.Atom("s", (0, 15, 12, 35), 1.), layout.Atom("i", (16, 5, 21, 35), 1.),
                     layout.Atom(r"\Pi", (25, top, 43, 35), 1.), fraction]
            self.assertEqual(layout._compose(atoms), expected + fraction.text)
        for top, expected in [(15, r"\operatorname{ctg}"), (27, r"ct_{g}")]:
            atoms = [layout.Atom("c", (0, 15, 12, 35), 1.), layout.Atom("t", (16, 9, 24, 35), 1.),
                     layout.Atom("g", (25, top, 43, 43), 1., "_"), fraction]
            self.assertEqual(layout._compose(atoms), expected + fraction.text)

    def test_display_continuation_needs_a_complete_rhs_and_aligned_rule(self):
        equals = layout.Atom("=", (0, 20, 25, 30), .99)
        letter = layout.Atom("x", (30, 16, 49, 37), .99)
        ratio = layout.Atom(r"\frac{2}{3}", (52, 23, 80, 26), .98)
        row = [equals, letter, ratio]
        self.assertIsNone(layout._compose(row))
        self.assertEqual(layout._continuation(row), r"=x\frac{2}{3}")
        self.assertIsNone(layout._continuation(row+[equals]))
        self.assertIsNone(layout._continuation([equals, equals, ratio]))
        ratio.box = (52, 6, 80, 9)
        self.assertIsNone(layout._continuation(row))
        second = layout.Atom("=", (52, 20, 77, 30), .99)
        last = layout.Atom("1", (85, 15, 96, 37), .99)
        self.assertEqual(layout._continuation([equals, letter, second, last]), "=x=1")
        second.box = (52, 36, 77, 46)
        self.assertIsNone(layout._continuation([equals, letter, second, last]))

    def test_trailing_equality_requires_an_aligned_complete_equation(self):
        name = layout.Atom("x", (0, 10, 15, 39), .99)
        equals = layout.Atom("=", (22, 18, 47, 28), .99)
        ratio = layout.Atom(r"\frac{1}{3}", (52, 22, 76, 25), .98)
        last = layout.Atom("=", (82, 19, 108, 29), .99)
        row = [name, equals, ratio, last]
        self.assertEqual(layout._continuation(row), r"x=\frac{1}{3}=")
        self.assertIsNone(layout._continuation([name, ratio, last]))
        self.assertIsNone(layout._continuation([name, equals, name, last]))
        last.box = (82, 38, 108, 48)
        self.assertIsNone(layout._continuation(row))

    def test_one_sided_limit_keeps_the_last_digit_beside_a_fraction(self):
        mask = np.zeros((88, 140), dtype=bool)
        mask[20:48, 28:47] = mask[28:48, 50:76] = True
        mask[58:74, :16] = mask[54:75, 43:57] = mask[54:75, 90:104] = True
        mask[62:65, 20:39] = mask[58:69, 36:39] = True
        mask[62:65, 64:81] = mask[55:72, 71:74] = True
        mask[55:75, 119:137] = True
        marks = set(_display.components(mask))
        arrow = next(m for m in marks if m.left == 20)
        lower, upper = geometry._limit(marks, arrow)
        self.assertEqual({m.left for m in lower}, {0, 20, 43, 64, 90})
        self.assertEqual({m.left for m in upper}, {28, 50})

    def test_continuation_can_start_with_a_partly_filled_equals(self):
        gray = np.full((50, 180), 255, dtype=np.uint8)
        gray[17:29, 2:33] = 0
        gray[20:25, 40:73] = 0
        for i in range(4):
            gray[10:30, 82+18*i:92+18*i] = 0
        marks = _display.components(gray < 170)
        self.assertIsNone(geometry.reconnect(gray, marks, continuation=True))
        gray[23, 6:20] = 255
        marks = _display.components(gray < 170)
        self.assertIsNone(geometry.reconnect(gray, marks))
        separated = geometry.reconnect(gray, marks, continuation=True)
        self.assertEqual(len(_display.components(separated < 170)), len(marks)+1)
        self.assertEqual(gray[23, 4], 0)
        gray[20:25, 40:73] = 255
        self.assertIsNone(geometry.reconnect(gray, _display.components(gray < 170), continuation=True))

    def test_unit_in_a_small_power_requires_a_matching_digit(self):
        gray = np.full((40, 100), 255, dtype=np.uint8)
        for left in (4, 30):
            gray[2:21, left+1:left+5] = 0
            gray[2:5, left:left+6] = gray[19:21, left:left+6] = 0
        numerator = (4, 2, 10, 21)
        digit = layout.Atom("1", (30, 2, 36, 21), .96)
        self.assertFalse(layout._unit_power(gray, numerator, []))
        self.assertTrue(layout._unit_power(gray, numerator, [digit]))
        digit.score = .71
        self.assertFalse(layout._unit_power(gray, numerator, [digit]))
        digit.score = .99
        digit.box = (30, 2, 36, 30)
        self.assertFalse(layout._unit_power(gray, numerator, [digit]))

    def test_detached_period_and_ellipsis_are_preserved(self):
        for dots in ((42,), (3, 10, 17), (3, 32, 61)):
            mask = np.zeros((42, 80), dtype=bool)
            for x in dots:
                mask[-2:, x:x+2] = True
            marks = _display.components(mask)
            self.assertEqual(geometry.trim_edge(marks, len(mask)), marks)

    def test_root_degree_stays_outside_the_nested_numerator(self):
        image = Image.new("L", (184, 95), 255)
        pen = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=37)
        pen.text((5, 34), "R", font=font, anchor="lt", fill=0)
        pen.rectangle((38, 39, 66, 42), fill=0)
        pen.rectangle((38, 49, 66, 52), fill=0)
        pen.line([(77, 44), (85, 40), (102, 87), (134, 5)], fill=0, width=3)
        pen.rectangle((138, 5, 179, 8), fill=0)
        pen.text((82, 10), "3", font=ImageFont.load_default(size=25), anchor="lt", fill=0)
        pen.text((144, 16), "2", font=font, anchor="lt", fill=0)
        pen.rectangle((138, 46, 177, 49), fill=0)
        pen.text((144, 56), "5", font=font, anchor="lt", fill=0)
        for reader in (self.reader, Reader("inline")):
            self.assertEqual(reader.recognize(image).latex, r"R=\sqrt[3]{\frac{2}{5}}")

    def test_low_radical_hook_needs_ink_in_the_degree_position(self):
        image = Image.new("L", (90, 60), 255)
        pen = ImageDraw.Draw(image)
        pen.line([(3, 31), (6, 28), (8, 52), (43, 3)], fill=0, width=3)
        pen.rectangle((48, 3, 83, 6), fill=0)
        pen.rectangle((51, 22, 72, 44), fill=0)

        def fields():
            return list(geometry.split(_display.components(np.asarray(image) < 120)))

        self.assertNotIn("sqrt", [kind for kind, _, _ in fields()])
        pen.rectangle((4, 3, 15, 19), outline=0, width=2)
        pen.rectangle((8, 9, 10, 11), fill=0)
        (kind, _, (body, index)), = fields()
        self.assertEqual(kind, "sqrt")
        self.assertEqual(len(body), 1)
        self.assertEqual(len(index), 2)

    def test_fraction_dot_must_be_on_the_math_axis(self):
        a = layout.Atom("0", (2, 14, 21, 43), 1.)
        b = layout.Atom(r"\frac{x}{y}", (42, 31, 82, 36), 1.)
        comma = layout.Atom(",", (25, 37, 32, 46), 1.)
        dot = layout.Atom(".", (25, 30, 32, 37), 1.)
        self.assertEqual(layout._compose([a, comma, b]), r"0,\frac{x}{y}")
        self.assertEqual(layout._compose([a, dot, b]), r"0\cdot\frac{x}{y}")

    def test_centred_product_dot_needs_the_spacing_of_an_operator(self):
        atom = layout.Atom
        a = atom("4", (1, 3, 18, 30), .99)
        b = atom("2", (51, 2, 67, 29), .99)
        dot = atom(".", (31, 15, 37, 21), .99)
        self.assertEqual(layout._compose([a, dot, b]), r"4\cdot2")
        for box in ((20, 15, 26, 21), (31, 25, 37, 31)):
            dot.box = box
            self.assertIsNone(layout._compose([a, dot, b]))

    def test_stacked_angles_follow_the_vertical_reading_order(self):
        upper = layout.Atom("<", (15, 2, 38, 24), .99)
        lower = layout.Atom(">", (14, 29, 38, 51), .99)
        self.assertEqual(layout._stacked_angle(lower, upper).text, r"\lessgtr")
        upper.text, lower.text = ">", "<"
        self.assertEqual(layout._stacked_angle(lower, upper).text, r"\gtrless")
        lower.box = (40, 2, 64, 24)
        self.assertIsNone(layout._stacked_angle(lower, upper))

    def test_repeated_equals_requires_white_space_between_rows(self):
        mask = np.zeros((74, 320), bool)
        for i in range(5):
            mask[4:30, 10+i*43:29+i*43] = mask[47:70, 100+i*43:119+i*43] = True
        mask[11:14, 228:258] = mask[18:21, 228:258] = True
        mask[52:55, 30:60] = mask[59:62, 30:60] = True
        rows = geometry.wrapped(_display.components(mask))
        self.assertEqual([len(s) for s in rows], [7, 7])
        mask[25:55, 129:131] = True
        self.assertIsNone(geometry.wrapped(_display.components(mask)))
        mask[25:55, 129:131] = mask[59:62, 30:60] = False
        self.assertIsNone(geometry.wrapped(_display.components(mask)))

    def test_repeated_equals_needs_complete_independent_sides(self):
        atom = lambda s: layout.Atom(s, (0, 0, 12, 24), .99)
        top = list(map(atom, ["x", "=", r"\frac{2}{3}", "="]))
        lower = list(map(atom, ["=", "y", "+", "z"]))
        parser = layout.Parser(np.zeros((1, 1)), None)
        def result():
            with patch.object(parser, "row", side_effect=[top, lower]):
                return parser.wrapped(([], []))
        self.assertEqual(result()[0], r"x=\frac{2}{3}=y+z")
        lower[0].score = .65
        self.assertIsNone(result())
        lower[0].score = .99
        lower.pop()
        self.assertIsNone(result())

    def test_equation_number_must_follow_a_separate_full_stop(self):
        terms = [layout.Atom(c, (i*27, 0, i*27+13, 30), .99)
                 for i, c in enumerate(["x", "=", r"\sqrt{2}", ".", "(", "1", "3", ")"])]
        self.assertEqual(layout._numbered(terms), r"x=\sqrt{2}.\quad(13)")
        terms[2].text = "0"
        self.assertIsNone(layout._numbered(terms))
        terms[2].text = r"\sqrt{2}"
        terms[3].text = "+"
        self.assertIsNone(layout._numbered(terms))

    def test_prose_can_close_only_after_a_complete_display(self):
        terms = [layout.Atom(c, (i*22, 18, i*22+18, 23), .99)
                 for i, c in enumerate(["a", "=", "b", "=", r"\frac{x}{y}", ")", "."])]
        terms[-2].box = (110, 0, 119, 41)
        self.assertEqual(layout._continuation(terms), r"a=b=\frac{x}{y}).")
        terms[-2].box = (110, 0, 119, 25)
        self.assertIsNone(layout._continuation(terms))

    def test_comma_needs_a_tail_even_after_a_tall_delimiter(self):
        mask = np.ones((9, 7), dtype=bool)
        mask[-2:, 4:] = False
        self.assertEqual(layout._stop(_display.components(mask)[0]), ",")
        mask[-2:, 4:6] = True
        self.assertEqual(layout._stop(_display.components(mask)[0]), ".")

    def test_terminal_speck_requires_a_stop_above_it_on_the_baseline(self):
        ink = np.zeros((50, 90), dtype=np.uint8)
        for end, expected in [((77, 43, 82, 48), "a(x)."), ((77, 30, 82, 35), None),
                              ((69, 43, 74, 48), None)]:
            boxes = [(2, 10, 21, 35), (24, 1, 33, 40), (36, 10, 52, 35),
                     (55, 1, 64, 40), (68, 30, 73, 35), end]
            row = (list("a(x).."), [""]*6, boxes, [1.]*6, {80}, dict.fromkeys(boxes, (None,)), None)
            reader = SimpleNamespace(runs=lambda *a, **k: [row])
            atoms = layout._literal(ink, 0, 0, reader)
            self.assertEqual("".join(a.text for a in atoms) if atoms else None, expected)

    def test_crop_noise_must_be_well_outside_the_literal_line(self):
        for y, top in [(0, 32), (23, 23)]:
            mask = np.zeros((86, 90), dtype=bool)
            mask[32:62, 10:81:20] = mask[y:y+4, 10:14] = mask[81:83, 40:48] = True
            parser = layout.Parser(np.where(mask, 0, 255).astype(np.uint8), None)
            with patch.object(layout, "_literal", return_value=[]) as read:
                parser.literal(_display.components(mask))
                ink, x, t, _ = read.call_args.args
                self.assertEqual((x, t, ink.shape[0]), (10, top, 62-top))

    def test_domain_above_an_integral_requires_both_hooks(self):
        for hooks in (True, False):
            image = Image.new("L", (90, 110), 0)
            pen = ImageDraw.Draw(image)
            path = [(22, 97), (25, 101), (29, 101), (32, 96), (42, 40), (45, 35), (49, 35), (52, 39)]
            pen.line(path if hooks else [(22, 101), (52, 35)], 255, width=4)
            pen.rectangle((29, 5, 47, 24), 255)
            marks = set(_display.components(np.asarray(image) > 0))
            stem = max(marks, key=lambda m: m.h)
            answer = geometry._integral(marks, stem)
            self.assertEqual(answer, ([stem], ([], list(marks-{stem}))) if hooks else None)

    def test_slanted_integral_has_two_separate_side_limits(self):
        image = Image.new("L", (170, 116), 255)
        pen = ImageDraw.Draw(image)
        pen.line([(6, 101), (8, 104), (12, 104), (15, 100), (32, 13), (36, 9), (40, 9), (43, 12)],
                 fill=0, width=3)
        font = ImageFont.load_default(size=24)
        pen.text((34, 88), "4", font=font, anchor="lt", fill=0)
        pen.text((50, 8), "2", font=font, anchor="lt", fill=0)
        pen.text((72, 43), "3", font=ImageFont.load_default(size=39), anchor="lt", fill=0)
        parser = layout.Parser(np.asarray(image), _print.PrintReader())
        self.assertEqual(parser.recognize()[0], r"\int_{4}^{2} 3")

    def test_faded_integral_requires_a_matching_hook_and_both_limits(self):
        mask = np.zeros((109, 60), dtype=bool)
        mask[8:11, 23:33] = mask[8:15, 29:33] = True
        mask[102:105, 5:15] = mask[98:105, 5:9] = True
        for y in range(14, 104):
            x = round(23-(y-14)*.11)
            mask[y, x:x+3] = True
        mask[9:22, 38:49] = mask[85:101, 24:34] = True
        marks = set(_display.components(mask))
        stem = max(marks, key=lambda m: m.h)
        tip = next(m for m in marks if m.top == 8)
        base = next(m for m in marks if m.top == 85)
        consumed, (lower, upper) = geometry._integral(marks, stem)
        self.assertEqual(set(consumed), {stem, tip})
        self.assertEqual(lower, [base])
        self.assertEqual(len(upper), 1)
        for missing in (base, tip):
            self.assertIsNone(geometry._integral(marks-{missing}, stem))

    def test_overline_applies_only_to_the_group_under_the_rule(self):
        image = Image.new("L", (255, 120), 255)
        pen = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=31)
        pen.text((15, 18), "2", font=font, anchor="lt", fill=0)
        pen.text((15, 68), "y", font=font, anchor="lt", fill=0)
        pen.rectangle((5, 51, 43, 53), fill=0)
        pen.text((70, 40), "(a+b)", font=font, anchor="lt", fill=0)
        pen.rectangle((69, 31, 143, 33), fill=0)
        self.assertEqual(self.reader.recognize(image).latex, r"\frac{2}{y}\overline{(a+b)}")

    def test_field_confirmation_respects_nested_scripts_and_missing_readings(self):
        tokens = [r"\frac", "{", object(), "}", "{", object(), "}"]
        latex = r"\frac{x_{i}+o}{y}"
        for value, score, retry, expected in [
                ("x_{i}+0", .99, False, r"\frac{x_{i}+0}{y}"),
                ("x_{i}+0", .99, True, latex),
                ("x_{i}+0", .87, False, latex),
                ("x_{j}+0", .99, False, latex),
                ("x_{i}+9", .99, False, latex)]:
            entries = [((value, score), retry), (None, True)]
            self.assertEqual(_display._confirm_fields(latex, tokens, entries), expected)
            for other in (r"\frac{x_{i}+o}{y}+z", r"a^{\frac{x_{i}+o}{y}}"):
                self.assertEqual(_display._confirm_fields(other, tokens, entries), other)

    def test_missing_denominator_does_not_consume_the_following_crop(self):
        first, second = self.reader.recognize_many([
            fraction(raised=True, negative=True, complete=False), fraction(raised=True)])
        self.assertIsNone(first)
        self.assertEqual(second.latex, r"a^{\frac{2}{3}}")

    def test_wide_ink_must_not_collapse_to_a_minus(self):
        ink = np.zeros((11, 92), dtype=np.uint8)
        ink[1:4, :34] = ink[8:, :34] = ink[4:7, 47:] = 255
        atoms = layout._literal(ink, 18, 30, _print.PrintReader())
        self.assertEqual([a.text for a in atoms], ["=", "-"])

    def test_a_touching_rule_needs_ink_on_both_sides(self):
        mask = np.zeros((60, 120), dtype=bool)
        mask[28:31, 5:110] = True
        mask[31:53, 56:66] = True
        marks = _display.components(mask)
        self.assertFalse(geometry.stacked(marks))
        mask[4:22, 38:50] = True
        mask[4:22, 53:65] = True
        free = geometry._separate_rules(_display.components(mask))
        (kind, box, args), = geometry.split(free)
        self.assertEqual(kind, "frac")
        self.assertEqual(box, (5, 28, 110, 31))
        self.assertEqual([len(part) for part in args], [2, 1])

    def test_compact_rule_may_touch_one_or_both_digits(self):
        mask = np.zeros((44, 27), dtype=bool)
        mask[21:24, 4:22] = True
        mask[3:21, 10:16] = True
        mask[24:42, 8:18] = True
        for separated in (False, True):
            if separated:
                mask[20] = False
            free = geometry._separate_rules(_display.components(mask))
            (kind, box, args), = geometry.split(free)
            self.assertEqual((kind, box), ("frac", (4, 21, 22, 24)))
            self.assertEqual([len(part) for part in args], [1, 1])
        # A capital H has a similar crossbar but no overhang.
        mask[:] = False
        mask[21:24, 4:22] = True
        mask[3:42, 4:8] = mask[3:42, 18:22] = True
        self.assertFalse(geometry.stacked(_display.components(mask)))

    def test_radical_stop_uses_two_nearby_baselines(self):
        a = layout.Atom
        row = [a("d", (0, 3, 20, 31), .99), a("u", (23, 12, 38, 31), .99),
               a("=", (52, 13, 78, 26), .99), a(r"\sqrt{x}", (90, 1, 137, 28), .99)]
        for bottom, mark in ((31, "."), (36, ",")):
            self.assertEqual(layout._compose(row+[a(",", (141, 24, 143, bottom), .96)]), r"du=\sqrt{x}"+mark)

    def test_square_delimiter_needs_both_serifs_and_a_straight_stem(self):
        mask = np.zeros((90, 18), dtype=bool)
        mask[:, :4] = mask[:2, :16] = True
        mark, = _display.components(mask)
        self.assertIsNone(layout._delimiter(mark))
        mask[-2:, :16] = True
        for view, expected in [(mask, "["), (mask[:, ::-1], "]")]:
            mark, = _display.components(view)
            self.assertEqual(layout._delimiter(mark), expected)

    def test_asymmetric_fraction_has_two_reference_lines_for_continuation(self):
        a = layout.Atom
        atoms = [a("x", (0, 54, 18, 76), .99), a("=", (22, 61, 43, 69), .99),
                 a("[", (52, 1, 67, 87), .99), a(r"\frac{1}{3}", (70, 64, 158, 66), .99),
                 a("]", (164, 1, 178, 87), .99), a("1", (179, 2, 187, 14), .99, "^"),
                 a("/", (188, 2, 197, 23), .95, "^"), a(r"\alpha", (198, 15, 208, 23), .99, "^"),
                 a("=", (215, 40, 236, 48), .99)]
        self.assertEqual(layout._continuation(atoms), r"x=[\frac{1}{3}]^{1/\alpha}=")
        atoms[-1].box = (215, 23, 236, 31)
        self.assertIsNone(layout._continuation(atoms))
        atoms[-1].box = (215, 40, 236, 48)
        atoms[3].box = (70, 30, 158, 32)
        self.assertIsNone(layout._continuation(atoms))

    def test_operand_can_touch_a_tall_opening_parenthesis(self):
        mask = np.zeros((90, 30), dtype=bool)
        for y in range(88):
            x = round(.007*(y-44)**2)
            mask[y, x:x+4] = True
        mark, = _display.components(mask)
        self.assertEqual(layout._delimiter(mark), "(")
        self.assertIsNone(layout._touching_operand(mark))
        mask[32:57, 12:17] = True
        mask[33:35, 3:12] = mask[55:57, 3:21] = True
        joined, = _display.components(mask)
        inside = layout._touching_operand(joined)
        self.assertEqual((inside.top, inside.bottom, inside.right), (32, 57, 21))
        # A thick connection is part of the glyph itself.
        mask[33:57, 3:14] = True
        solid, = _display.components(mask)
        self.assertIsNone(layout._touching_operand(solid))

    def test_identical_glyphs_in_a_single_row_do_not_form_a_display(self):
        mask = np.zeros((70, 172), dtype=bool)
        mask[15:48, 4:18] = mask[15:48, 106:130] = True
        mask[29:33, 40:76] = mask[36:40, 40:76] = True
        self.assertFalse(geometry.stacked(_display.components(mask)))
        self.assertIsNone(self.reader.recognize(Image.fromarray(np.where(mask, 0, 255).astype("uint8"))))

    def test_isolated_print_rows_require_opt_in_and_visible_equals(self):
        def line(text):
            image = Image.new("L", (240, 56), 255)
            ImageDraw.Draw(image).text((4, 4), text, anchor="lt", fill=0, font=ImageFont.load_default(size=34))
            return image

        row = line("x = y + z")
        self.assertIsNone(self.reader.recognize(row))
        crops = [row, line("x - y - z"), line("x = y +"), line("the next line"), row]
        results = self.reader.recognize_many(iter(crops), equation_rows=True)
        self.assertEqual([r.latex if r else None for r in results], ["x=y+z", None, None, None, "x=y+z"])
        self.assertIsNone(self.reader.recognize(row))
        with self.assertRaisesRegex(ValueError, "display"):
            Reader("inline").recognize(row, equation_rows=True)

    def test_isolated_equation_requires_every_printed_relation(self):
        mask = np.zeros((36, 240), dtype=bool)
        for x in (4, 104, 210):
            mask[:, x:x+12] = True
        for x in (48, 150):
            mask[12:15, x:x+22] = mask[20:23, x:x+22] = True
        image = Image.fromarray(np.where(mask, 0, 255).astype("uint8"))
        with patch.object(_print.PrintReader, "read", return_value=("a=b+c", .99)):
            self.assertIsNone(self.reader.recognize(image, equation_rows=True))
        with patch.object(_print.PrintReader, "read", return_value=("a=b=c", .99)):
            self.assertEqual(self.reader.recognize(image, equation_rows=True).latex, "a=b=c")
        mask[28:31, 48:70] = True
        self.assertEqual(geometry.equation_axes(_display.components(mask), *mask.shape), (0, False))

    def test_compact_equation_still_needs_two_matching_bars(self):
        mask = np.zeros((40, 108), dtype=bool)
        mask[:, 4:24] = mask[9:, 72:98] = mask[17:20, 32:64] = True
        self.assertEqual(geometry.equation_axes(_display.components(mask), *mask.shape), (0, False))
        mask[24:27, 32:64] = True
        self.assertEqual(geometry.equation_axes(_display.components(mask), *mask.shape), (1, False))

    def test_lowered_equality_requires_a_visible_evaluation_bar_and_condition(self):
        mask = np.zeros((46, 224), dtype=bool)
        mask[1:36, :26] = mask[12:42, 195:] = True
        mask[24:40, 47:63] = mask[24:40, 92:107] = True
        mask[27:30, 66:85] = mask[34:37, 66:85] = True
        mask[17:21, 132:165] = mask[25:29, 132:165] = True
        self.assertEqual(geometry.equation_axes(_display.components(mask), *mask.shape), (0, False))
        mask[:, 39:44] = True
        self.assertEqual(geometry.equation_axes(_display.components(mask), *mask.shape), (2, True))
        image = Image.fromarray(np.where(mask, 0, 255).astype("uint8"))
        with patch.object(_print.PrintReader, "read", return_value=("Pk=x=y", .99)):
            self.assertIsNone(self.reader.recognize(image, equation_rows=True))
        with patch.object(_print.PrintReader, "read", return_value=("P|_{x=x}=y", .99)):
            self.assertEqual(self.reader.recognize(image, equation_rows=True).latex, "P|_{x=x}=y")

    def test_inequality_reading_needs_the_printed_angles_and_their_bars(self):
        image = Image.new("L", (195, 40), 255)
        pen = ImageDraw.Draw(image)
        for x in (4, 90, 177):
            pen.rectangle((x, 1, x+12, 38), fill=0)
        pen.line([(70, 5), (40, 18), (70, 30)], fill=0, width=2)
        self.assertEqual(geometry.inequalities(_display.components(np.asarray(image) < 128), 40, 195), ())
        pen.line([(38, 24), (68, 36)], fill=0, width=2)
        pen.line([(160, 4), (130, 18), (160, 31)], fill=0, width=2)
        self.assertIsNone(self.reader.recognize(image))
        for value in [r"a\geq b<c", "a<b<c", r"a\leq b", r"a\leq b<c"]:
            with patch.object(_print.PrintReader, "read", return_value=(value, .99)):
                guess = self.reader.recognize(image, equation_rows=True)
                self.assertEqual(guess.latex if guess else None, value if value == r"a\leq b<c" else None)
