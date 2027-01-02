from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from fastimr import Reader, _alphabet, _expression, _notation, _print, _print_choice, _print_segments


DATA = Path(__file__).with_name("data")


class PrintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = _print.PrintReader()

    def test_interline_noise_must_be_clipped_on_both_edges(self):
        ink = np.zeros((60, 160), np.uint8)
        ink[14:50, 10:150:3] = 255
        ink[1:6, 46:50] = 255
        self.assertIsNone(_print_segments._interline(ink))
        ink[53:60, 118:121] = 255
        np.testing.assert_array_equal(_print_segments._interline(ink), ink[14:50])

    def test_paired_quotes_need_opposite_bowls_above_the_expression(self):
        ink = np.zeros((60, 220), np.uint8)
        ink[7:21, 7:10] = 255
        ink[16:23, 7:17] = 255
        ink[20:51, 35:65] = ink[20:51, 88:118] = ink[20:51, 143:173] = 255
        self.assertIsNone(_print_segments._quoted_span(ink))
        left = ink[7:23, 7:17].copy()
        ink[7:23, 195:205] = left
        self.assertIsNone(_print_segments._quoted_span(ink))
        ink[7:23, 195:205] = left[::-1, ::-1]
        self.assertEqual(_print_segments._quoted_span(ink), (34, 174))
        ink[23:50, 7:10] = 255
        self.assertIsNone(_print_segments._quoted_span(ink))
        ink[:, :19] = ink[:, 190:] = 0
        ink[7:23, 7:13] = ink[7:23, 195:201] = 255
        self.assertIsNone(_print_segments._quoted_span(ink))

    def test_corner_ink_requires_a_clear_gap_in_both_directions(self):
        for x, y, keep in [(1, 1, False), (25, 1, True), (1, 8, True)]:
            gray = np.full((60, 160), 255, np.uint8)
            gray[20:53, 32:143:3] = 0
            gray[y:y+6, x:x+6] = 0
            ink = _print_segments._normalize(Image.fromarray(gray))
            self.assertEqual(bool(ink[y:y+6].any()), keep)
            self.assertTrue(ink[20:53].any())

    def test_strong_threshold_must_not_erase_a_faint_companion_script(self):
        boxes = ((2, 14, 23, 38), (23, 36, 41, 50), (48, 13, 84, 45))
        ink = np.zeros((52, 86), np.uint8)
        ink[2:15, 35:48] = 120
        upper = (35, 2, 48, 15)
        for label, score, cutoff, keep in [(r"\ast", .98, 165, True), ("2", .97, 150, True),
                                            ("2", .80, 150, False), ("a", .99, 150, False),
                                            (r"\ast", .98, 80, False)]:
            views = {boxes: {cutoff}}
            data = {}
            for box, c in zip((*boxes, upper), ["d", "n", r"\leq", label], strict=True):
                row = np.zeros(len(_print.LABELS))
                row[_print.LABELS.index(c)] = score
                data[box] = row, None
            _print._faint_power(None, ink, views, data)
            self.assertEqual(views, {(boxes[:2]+(upper,)+boxes[2:]) if keep else boxes: {cutoff}})
        ink[1:3, 5:48] = 255
        self.assertIsNone(_print_segments._interline(ink))

    def test_detached_descender_belongs_to_second_letter(self):
        ink = np.zeros((38, 43), bool)
        ink[:31, :22] = ink[33:, 21:26] = True
        ink[9:16, 24:] = ink[16:, 29:] = True
        self.assertEqual(_print_segments._separate(ink), [[0, 0, 22, 31], [21, 9, 43, 38]])

    def test_tail_of_a_brace_can_reach_over_a_comma(self):
        boxes = [[0, 0, 15, 38], [11, 23, 18, 37]]
        mask = np.zeros((38, 18), bool)
        with patch.object(_print_segments, "_islands", return_value=boxes):
            self.assertEqual(_print_segments._separate(mask), boxes)
            boxes[1][1] = 15
            self.assertNotEqual(_print_segments._separate(mask), boxes)

    def test_width_of_closing_brace_guides_cut_through_touching_digit(self):
        ink = np.zeros((40, 55), np.uint8)
        ink[1:39, 2:17] = ink[2:33, 14:32] = 255
        fused = (2, 1, 32, 39)
        self.assertIn(((2, 1, 16, 39), (13, 2, 32, 33)),
                      list(_print_segments._bracket_cuts(ink, fused, (35, 1, 50, 39))))
        self.assertFalse(list(_print_segments._bracket_cuts(ink, fused, (35, 8, 50, 39))))
        for score, expected in ((.97, True), (.91, False)):
            self.assertEqual(_print_choice.accept("v_{b}", r"\{0\},", score, gated=True,
                                                 original_confidence=.44), expected)

    def test_slanted_colon_can_share_columns_with_a_capital(self):
        mask = np.zeros((27, 31), bool)
        boxes = [[0, 0, 23, 26], [22, 22, 27, 27], [26, 8, 31, 13]]
        with patch.object(_print_segments, "_islands", return_value=boxes):
            split = _print_segments._separate(mask)
        self.assertEqual(split, [boxes[0], [22, 8, 31, 27]])
        self.assertEqual(_notation.compose(["T", ":"], ["", ""], split, 0, 27), "T:")
        self.assertIsNone(_notation.compose(["t", ":"], ["", ""], split, 0, 27))

    def test_slanted_call_can_overlap_in_all_three_gaps(self):
        boxes = [[0, 1, 26, 26], [25, 0, 37, 30], [35, 9, 53, 27], [52, 0, 65, 30]]
        mask = np.zeros((30, 65), bool)
        with patch.object(_print_segments, "_islands", return_value=boxes):
            self.assertEqual(_print_segments._separate(mask), boxes)
            boxes[2][0] -= 6
            self.assertLess(len(_print_segments._separate(mask)), 4)

    def test_three_small_stems_need_strong_whole_glyph_evidence(self):
        ink = np.zeros((38, 84), np.uint8)
        boxes = ((2, 3, 28, 29), (32, 21, 38, 34), (39, 20, 45, 34), (46, 20, 54, 34))
        whole = (32, 20, 54, 34)

        def vote(c, score):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(c)] = score
            return row, None

        for last, letter, expected in [(.87, .99, True), (.98, .99, False), (.87, .94, False)]:
            data = {b: vote("i", .5) for b in boxes}
            data[boxes[-1]] = vote("i", last)
            data[whole] = vote("m", letter)
            for _, union in _print._joins(boxes, len(ink)):
                data[union] = vote("n", .91)
            views = {boxes: {80}}
            _print._repair(None, ink, views, data)
            self.assertEqual((boxes[0], whole) in views, expected)

    def test_minus_ignores_only_off_centre_specks(self):
        for x, bottom in [(45, 28), (58, 42), (73, 28)]:
            ink = np.zeros((46, 120), np.uint8)
            ink[22:28, 40:80] = ink[37:42, x:x+4] = 255
            boxes = next(_print_segments._bounds(ink, 80, allow_joined=True))
            self.assertEqual(boxes, ((40, 22, 80, bottom),))

    def test_short_letter_requires_two_sizes_and_another_classification(self):
        def votes(probability):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index("c")] = probability
            row[_print.LABELS.index(r"\mathcal{C}")] = 1-probability
            return row, None

        small, other = (30, 12, 45, 32), (31, 12, 45, 32)
        for top, probability, expected in [(2, .88, "c"), (9, .88, r"\mathcal{C}"), (2, .76, r"\mathcal{C}")]:
            labels = ["A", "x", r"\mathcal{C}"]
            boxes = [(0, top, 12, 32), (14, 12, 28, 32), small]
            _print._short_letter(labels, [1., 1., .86], [""]*3, boxes,
                                 {small: votes(.14), other: votes(probability)}, set())
            self.assertEqual(labels[-1], expected)

    def test_repeated_short_letters_supply_scale_for_a_template_match(self):
        for top, other, expected in [(10, "s", "s"), (0, "s", "S"), (10, "v", "S")]:
            labels = list("x=x+"+other+"+S")
            boxes = [(i*20, 10, i*20+15, 31) for i in range(len(labels))]
            boxes[-1] = (120, top, 136, 31)
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index("s")] = .32
            row[_print.LABELS.index("S")] = .68
            matched = {6}
            _print._short_letter(labels, [1.]*7, [""]*7, boxes, {boxes[-1]: (row, None)}, matched)
            self.assertEqual(labels[-1], expected)
            self.assertEqual(6 in matched, expected == "S")

    def test_lowercase_pair_in_parentheses_needs_both_size_and_ink(self):
        for top, other, support, expected in [(10, "u", .04, "v"), (2, "u", .04, "V"),
                                              (10, "U", .04, "V"), (10, "u", 0., "V")]:
            labels = list("("+other+",V)")
            boxes = [(1, 2, 11, 37), (12, 10, 31, 31), (34, 24, 39, 36),
                     (55, top, 73, 31), (75, 2, 85, 37)]
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index("V")] = 1-support
            row[_print.LABELS.index("v")] = support
            _print._short_letter(labels, [1.]*5, [""]*5, boxes, {boxes[3]: (row, None)}, set())
            self.assertEqual(labels[3], expected)

    def test_fractional_exponents_need_a_raised_slash_and_denominator(self):
        for text, boxes, expected in [
                ("n1/q,", [(3, 14, 27, 36), (31, 3, 39, 23), (48, 3, 57, 29),
                           (58, 8, 72, 29), (73, 29, 82, 46)], "n^{1/q},"),
                ("n-p/q", [(2, 14, 26, 36), (34, 10, 52, 14), (57, 7, 75, 27),
                           (83, 2, 91, 26), (93, 7, 108, 29)], "n^{-p/q}")]:
            labels = list(text)
            height = max(b[3] for b in boxes)-1
            levels = _notation.roles(labels, boxes, 2, height)
            self.assertEqual(_notation.compose(labels, levels, boxes, 2, height), expected)
            for idx in (text.index("/"), text.index("q")):
                lower = boxes.copy()
                x, y, r, b = lower[idx]
                lower[idx] = x, y+9, r, b+9
                levels = _notation.roles(labels, lower, 2, max(t[3] for t in lower)-1)
                self.assertEqual(levels[text.index("q")], "")

    def test_a_raised_group_preserves_the_powers_of_its_terms(self):
        labels = list("e-(x2+y2)")
        boxes = [(2, 20, 17, 40), (19, 16, 38, 19), (41, 5, 47, 28), (50, 10, 64, 25),
                 (67, 2, 76, 17), (78, 6, 98, 28), (99, 11, 112, 29), (115, 3, 124, 18),
                 (127, 5, 133, 28)]
        for base, expected in [(boxes[0], "e^{-(x^{2}+y^{2})}"), ((2, 9, 17, 26), "e-(x^{2}+y^{2})")]:
            boxes[0] = base
            height = max(b[3] for b in boxes)-2
            levels = _notation.roles(labels, boxes, 2, height)
            self.assertEqual(_notation.compose(labels, levels, boxes, 2, height), expected)
        self.assertIsNone(_notation.compose(list("e-(x+)"), [""]+["^"]*5, boxes[:6], 2, 38))

    def test_an_index_below_the_opener_is_outside_its_parentheses(self):
        boxes = [(2, 7, 17, 36), (16, 2, 28, 22), (16, 32, 30, 50), (32, 6, 40, 25), (48, 3, 53, 22)]
        self.assertIsNone(_notation.compose(list("I(k1)"), ["", "", "", "^", ""], boxes, 2, 48))
        boxes[1], boxes[2] = boxes[2], boxes[1]
        self.assertEqual(_notation.compose(list("Ik(1)"), ["", "_", "^", "^", "^"], boxes, 2, 48),
                         "I_{k}^{(1)}")

    def test_differential_shares_the_baseline_after_a_function(self):
        boxes = [(2, 4, 28, 45), (28, 4, 39, 40), (41, 13, 61, 33), (62, 4, 72, 39),
                 (86, 2, 107, 31), (105, 12, 124, 31)]
        labels = list("f(x)dx")
        self.assertEqual(_notation.roles(labels, boxes, 2, 43), [""]*6)
        for var in ["s", "S", r"\theta"]:
            self.assertEqual(_notation.compose(["d", var], ["", ""], boxes[-2:], 2, 29), "d"+var)
        boxes[4] = (86, 1, 99, 17)
        self.assertEqual(_notation.roles(labels, boxes, 1, 44)[4], "^")
        boxes = [(2, 9, 20, 29), (29, 2, 47, 28), (46, 10, 65, 29)]
        self.assertEqual(_notation.compose(list("xdx"), [""]*3, boxes, 2, 27), "xdx")
        self.assertIsNone(_notation.compose(list("ads"), [""]*3, boxes, 2, 27))

    def test_one_sided_limit_condition_requires_the_arrow_and_a_tight_sign(self):
        boxes = [(2, 2, 10, 24), (15, 6, 36, 18), (39, 7, 52, 24), (54, 3, 73, 26)]
        for op, gap, expected in [(r"\to", 2, r"t\to a+"), (r"\to", 12, None), ("=", 2, None)]:
            boxes[-1] = (52+gap, 3, 71+gap, 26)
            self.assertEqual(_notation.compose(["t", op, "a", "+"], [""]*4, boxes, 2, 24), expected)

    def test_tuple_sign_needs_the_height_of_the_operand(self):
        labels = list("(1,-2)")
        boxes = [(2, 2, 13, 36), (20, 5, 34, 33), (40, 28, 48, 37),
                 (52, 18, 73, 21), (77, 5, 92, 33), (96, 2, 107, 36)]
        self.assertEqual(_notation.compose(labels, [""]*6, boxes, 2, 35), "(1,-2)")
        boxes[3] = (52, 0, 56, 1)
        self.assertIsNone(_notation.compose(labels, [""]*6, boxes, 0, 37))

    def test_sum_with_a_baseline_term_and_a_small_upper_limit(self):
        labels = [r"\sum", "b", "n"]
        boxes = [(0, 2, 41, 51), (50, 6, 67, 34), (68, 28, 83, 42)]
        self.assertEqual(_notation.roles(labels, boxes, 2, 49), ["", "", "_"])
        boxes[1] = (44, 1, 55, 17)
        self.assertEqual(_notation.roles(labels[:2], boxes[:2], 1, 50), ["", "^"])

    def test_book_digit_does_not_replace_a_repeated_indexed_capital(self):
        boxes = [(1, 5, 15, 32), (21, 14, 53, 24), (58, 5, 72, 32), (75, 22, 84, 40)]
        for first, confidence, expected in [("I", .96, "I"), ("I", .72, "1"), ("X", .96, "1")]:
            labels = list(first+"=11")
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index("I")] = confidence
            matched = {2, 3}
            _print._unit_operand(labels, [.96]*4, ["", "", "", "_"], boxes,
                                 {boxes[2]: (row, None)}, matched)
            self.assertEqual(labels[2], expected)
            self.assertEqual(2 in matched, expected == "1")

    def test_letter_matches_alone_cannot_turn_prose_into_math(self):
        boxes = [(1, 8, 15, 22), (15, 1, 26, 22)]
        self.assertIsNone(_notation.compose(["0", "f"], ["", ""], boxes, 1, 21))
        boxes[0] = (1, 2, 15, 22)
        self.assertEqual(_notation.compose(["0", "f"], ["", ""], boxes, 1, 21), "0f")
        for width, expected in ((29, "Ex+S"), (90, None)):
            end = 45+width
            boxes = [(1, 2, 25, 29), (25, 11, 44, 29), (45, 2, end, 38), (end+1, 10, end+14, 30)]
            self.assertEqual(_notation.compose(list("Ex+S"), [""]*4, boxes, 2, 36), expected)

    def test_perpendicular_sign_requires_a_missing_operand_and_a_vertical_shift(self):
        base, above, beside = (1, 14, 17, 36), (20, 1, 40, 23), (20, 12, 40, 34)
        self.assertEqual(_notation.roles(["s", r"\perp"], [base, above], 1, 35), ["", "^"])
        for sign in [above, beside]:
            self.assertEqual(_notation.roles(["s", r"\perp", "v"], [base, sign, (42, 14, 60, 36)],
                                             1, 35), ["", "", ""])
        self.assertEqual(_notation.roles(["s", r"\perp"], [base, beside], 1, 35), ["", ""])

    def test_stop_after_a_superscript_uses_the_original_baseline(self):
        for bottom, expected in [(41, "."), (46, ",")]:
            boxes = [(3, 7, 27, 41), (30, 3, 49, 25), (56, bottom-8, 61, bottom)]
            data = {}
            for c, box in zip(["S", "2", ","], boxes, strict=True):
                row = np.zeros(len(_print.LABELS))
                row[_print.LABELS.index(c)] = 1.
                data[box] = row, None
            row[_print.LABELS.index(".")] = .35
            row[_print.LABELS.index(",")] = .65
            self.assertEqual(_print._read_glyphs(boxes, data)[0][-1], expected)

    def test_touching_first_prime_needs_two_separate_tapering_strokes(self):
        def votes(label, p):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(label)] = p
            return row, None

        letter, prime = (0, 5, 14, 32), (14, 0, 21, 12)
        body, single = (0, 0, 21, 32), (21, 0, 28, 12)
        whole, double = (0, 0, 28, 32), (14, 0, 28, 12)
        ink = np.zeros((32, 28), np.uint8)
        ink[5:, :14] = 255
        for i in range(12):
            for x in (14, 21):
                left = x+3-i//3
                ink[i, left:left+(5 if i < 4 else 3)] = 255
        data = {whole: votes("e", .99), body: votes("t", .62), single: votes("'", .99),
                letter: votes("t", .99), prime: votes("'", .8), double: votes("m", .46)}
        with patch.object(_print, "_cuts", return_value=[(letter, prime)]):
            for expected in [True, False]:
                views = {(body, single): {1}, (whole,): {2}}
                _print._unjoin(None, ink, views, data, fragment=True)
                self.assertEqual((letter, double) in views, expected)
                ink[:12, 14:28] = 255

    def test_dotted_indices_locate_a_touching_upper_stem(self):
        mask = np.zeros((50, 38), dtype=bool)
        mask[11:39, :24] = True
        mask[:4, 33:38] = mask[26:30, 33:38] = True
        mask[6:23, 31:35] = mask[32:50, 31:35] = True
        mask[20:23, 23:32] = mask[47:50, 24:32] = True
        boxes = _print_segments._separate(mask)
        self.assertEqual(boxes, [[0, 11, 24, 39], [24, 26, 38, 50], [24, 0, 38, 23]])
        self.assertEqual(_notation.roles(["G", "j", "j"], boxes, 0, 50), ["", "_", "^"])
        # A wide connected stroke is not a bridge.
        mask[12:22, 23:32] = True
        self.assertIsNone(_print_segments._touching_index(mask, _print_segments._islands(mask)))

    def test_a_touching_letter_power_needs_a_clear_split_and_a_rise(self):
        def vote(label, score=1.):
            scores = np.zeros(len(_print.LABELS))
            scores[_print.LABELS.index(label)] = score
            return scores, None

        ink = np.zeros((28, 112), np.uint8)
        whole, base = (0, 0, 40, 28), (0, 6, 25, 28)
        sign, arg = (51, 11, 81, 23), (87, 6, 112, 28)
        for letter, bottom, score, expected in [("q", 20, .999, True), ("a", 19, .996, True),
                                                 ("q", 20, .75, False), ("q", 23, .999, False)]:
            power = (25, 0, 40, bottom)
            data = {whole: vote(_notation.OTHER), base: vote("x"), power: vote(letter, score),
                    sign: vote("="), arg: vote("n")}
            views = {(whole, sign, arg): {120}}
            with patch.object(_print, "_cuts", return_value=[(base, power)]):
                _print._unjoin(None, ink, views, data)
            self.assertEqual((base, power, sign, arg) in views, expected)

    def test_only_a_raised_asterisk_can_be_cut_from_a_letter(self):
        def votes(label, p=1.):
            scores = np.zeros(len(_print.LABELS))
            scores[_print.LABELS.index(label)] = p
            return scores, None

        ink = np.zeros((30, 44), np.uint8)
        whole, letter = (0, 0, 44, 30), (0, 1, 31, 30)
        for top, expected in [(0, True), (10, False)]:
            mark = (31, top, 44, top+13)
            data = {whole: votes("m", .66), letter: votes("D"), mark: votes(r"\ast")}
            views = {(whole,): {130}}
            with patch.object(_print, "_cuts", return_value=[(letter, mark)]):
                _print._unjoin(None, ink, views, data)
            self.assertEqual((letter, mark) in views, expected)

    def test_a_clear_unmatched_delimiter_can_recover_a_joined_argument(self):
        def vote(label, score=1.):
            values = np.zeros(len(_print.LABELS))
            values[_print.LABELS.index(label)] = score
            return values, None

        ink = np.zeros((40, 48), np.uint8)
        fused, close = (0, 0, 33, 40), (34, 0, 48, 40)
        opening, arg = (0, 0, 12, 40), (12, 9, 33, 39)
        for end, score, expected in [(")", .99, True), ("]", .99, False), (")", .81, False)]:
            data = {opening: vote("("), arg: vote("p", score), fused: vote(r"\Phi", .96), close: vote(end)}
            views = {(fused, close): {75, 120}}
            with patch.object(_print, "_cuts", return_value=[(opening, arg)]):
                _print._unjoin(None, ink, views, data)
            self.assertEqual((opening, arg, close) in views, expected)

    def test_function_names_need_mathematical_context(self):
        for word, expected in [("y=arccosx.", r"y=\arccos x."),
                               ("y=ln(sinx)", r"y=\ln(\sin x)"),
                               ("y=tgx", r"y=\operatorname{tg}x"),
                               ("tr(AB)=tr(BA)", r"\operatorname{tr}(AB)=\operatorname{tr}(BA)"),
                               ("trA=B", r"\operatorname{tr}A=B"), ("try", None),
                               ("sin", None), ("sink", None), ("cost", None), ("logic", None)]:
            with self.subTest(word=word):
                boxes = [(i*15, 2, i*15+13, 27) for i in range(len(word))]
                self.assertEqual(_notation.compose(list(word), [""]*len(word), boxes, 2, 25), expected)

    def test_function_takes_two_factors_only_across_a_gap(self):
        labels = list("y=cosnx")
        for gap, expected in ((2, None), (11, r"y=\cos nx")):
            left = [i*15+(gap-2 if i >= 5 else 0) for i in range(len(labels))]
            boxes = [(x, 2, x+13, 27) for x in left]
            self.assertEqual(_notation.compose(labels, [""]*7, boxes, 2, 25), expected)
        # An integral can have more than one such factor before dt.
        labels = list("sinntsinmtdt")
        left = [i*15+10*sum(i >= k for k in (3, 5, 8, 10)) for i in range(len(labels))]
        boxes = [(x, 2, x+13, 27) for x in left]
        self.assertEqual(_notation.compose(labels, [""]*12, boxes, 2, 25, field=True),
                         r"\sin nt\sin mtdt")

    def test_narrow_upright_cosine_cannot_replace_a_subset_relation(self):
        boxes = [(2, 5, 12, 27), (15, 5, 30, 27), (33, 5, 45, 27), (58, 5, 74, 27)]
        for prefix, expected in (([], list("cos")), (["A"], [r"\subset", "0", "S"])):
            labels = prefix+[r"\subset", "0", "S", r"\theta"]
            positions = [(-28, 1, -6, 27)]*len(prefix)+boxes
            _print._function_case(labels, [.99]*len(labels), positions, {}, 27, fragment=True)
            self.assertEqual(labels, prefix+expected+[r"\theta"])

    def test_derivative_in_product_and_absolute_value_of_negative_term(self):
        for text, expected in (("2yy'=0", "2yy'=0"), ("yy=0", None),
                               ("|-x|>M", "|-x|>M"), ("|-|>M", None)):
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(text))]
            self.assertEqual(_notation.compose(list(text), [""]*len(text), boxes, 0, 30), expected)

    def test_operator_cut_needs_a_gap_before_its_argument(self):
        def vote(label, score=1.):
            scores = np.zeros(len(_print.LABELS))
            scores[_print.LABELS.index(label)] = score
            return scores, None

        ink = np.zeros((36, 132), np.uint8)
        fused, t, r = (0, 4, 23, 28), (0, 4, 10, 28), (10, 8, 23, 28)
        equals, result = (72, 12, 96, 24), (108, 0, 132, 28)
        for gap, expected in [(10, True), (2, False)]:
            arg = (23+gap, 0, 48+gap, 28)
            data = {fused: vote(r"\mathfrak{m}", .94), t: vote("t"), r: vote("r"),
                    arg: vote("A"), equals: vote("="), result: vote("B")}
            views = {(fused, arg, equals, result): {80}}
            with patch.object(_print, "_cuts", return_value=[(t, r)]):
                _print._unjoin(None, ink, views, data)
            self.assertEqual((t, r, arg, equals, result) in views, expected)

    def test_full_size_italic_descender_can_overlap_a_figure(self):
        base = (0, 0, 20, 31)
        for box, expected in [((16, 11, 40, 45), ""), ((19, 24, 34, 45), "_")]:
            self.assertEqual(_notation.roles(["4", "y"], [base, box], 0, 45), ["", expected])
        # A small script can be as tall as the x beneath a prime.
        pair = [(0, 17, 20, 37), (19, 26, 36, 46), (22, 0, 31, 11)]
        self.assertEqual(_notation.roles(["x", "y", "'"], pair, 0, 46), ["", "_", ""])

    def test_evaluation_bar_needs_a_low_small_equation(self):
        labels = list("P|x=x0=y")
        boxes = [(0, 2, 24, 36), (32, 0, 38, 46), (40, 24, 56, 40), (59, 27, 78, 37),
                 (83, 24, 98, 40), (99, 32, 109, 45), (122, 18, 154, 29), (164, 11, 186, 43)]
        roles = [""]*5 + ["_", "", ""]
        self.assertEqual(_notation.compose(labels, roles, boxes, 0, 46), "P|_{x=x_{0}}=y")
        boxes[3] = (59, 13, 78, 23)
        self.assertIsNone(_notation.compose(labels, roles, boxes, 0, 46))

    def test_derivative_order_level_with_a_tall_ascender(self):
        labels = list("f(n+1)(") + [r"\xi", ")"]
        boxes = [(0, 0, 16, 42), (19, 1, 26, 21), (30, 4, 44, 19), (50, 2, 69, 19),
                 (76, 3, 87, 21), (90, 1, 97, 21), (111, 2, 122, 42),
                 (125, 1, 142, 40), (144, 2, 155, 42)]
        for shift, expected in ((0, r"f^{(n+1)}(\xi)"), (16, r"f(n+1)(\xi)")):
            trial = boxes[:1]+[(x, y+shift, r, b+shift) for x, y, r, b in boxes[1:6]]+boxes[6:]
            roles = _notation.roles(labels, trial, 0, 42)
            self.assertEqual(_notation.compose(labels, roles, trial, 0, 42), expected)

    def test_arithmetic_exponent_relative_to_closing_delimiter(self):
        labels = list("(x-a)n+1")
        base = [(0, 2, 10, 34), (12, 8, 30, 28), (35, 16, 69, 20), (74, 9, 92, 28), (94, 1, 103, 34)]
        for offset, expected in ((0, "(x-a)^{n+1}"), (11, "(x-a)n+1")):
            boxes = base + [(106, 4+offset, 121, 19+offset), (127, 2+offset, 145, 19+offset),
                            (151, offset, 163, 17+offset)]
            roles = _notation.roles(labels, boxes, 0, 34)
            self.assertEqual(_notation.compose(labels, roles, boxes, 0, 34), expected)

    def test_parenthesized_order_at_cap_height_uses_both_lower_edges(self):
        labels = list("I(2)")
        boxes = [(2, 3, 17, 30), (23, 2, 28, 21), (33, 3, 43, 20), (49, 2, 53, 21)]
        for offset, expected in ((0, "I^{(2)}"), (8, "I(2)")):
            trial = boxes[:1]+[(x, y+offset, r, b+offset) for x, y, r, b in boxes[1:]]
            roles = _notation.roles(labels, trial, 2, 28)
            self.assertEqual(_notation.compose(labels, roles, trial, 2, 28), expected)
        boxes[-1] = (49, 2, 53, 26)
        self.assertEqual(_notation.roles(labels, boxes, 2, 28), [""]*4)

    def test_two_independent_script_columns_continue_on_their_own_rows(self):
        ink = np.zeros((50, 173), np.uint8)
        base, high = (2, 2, 27, 36), (31, 3, 43, 21)
        low = [(31, 30, 41, 48), (46, 30, 56, 48)]
        right, index = (82, 9, 97, 37), (102, 29, 112, 45)
        order = [(104, 2, 110, 21), (114, 4, 125, 20), (129, 2, 134, 21)]
        boxes = (base, high, *low, (60, 16, 79, 24), right, index, *order)
        for x, y, r, b in boxes:
            ink[y:b, x:r] = 255
        self.assertIn(boxes, _print_segments._views(ink))
        labels = list("A011=I1(2)")
        roles = _notation.roles(labels, boxes, 2, 46)
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 46), "A^{0}_{11}=I_{1}^{(2)}")

    def test_only_repeated_clipped_flecks_leave_a_long_expression(self):
        ink = np.zeros((40, 160), np.uint8)
        ink[15:30, 12:31] = ink[10:30, 121:141] = 255
        ink[0:2, 15:18] = ink[0, 130:132] = 255
        # A real dot above a short stem must stay in the image.
        ink[0:6, 70:75] = ink[12:30, 70:75] = 255
        clean = _print_segments._normalize(Image.fromarray(255-ink))
        self.assertFalse(clean[:2, :34].any())
        self.assertFalse(clean[:2, 120:].any())
        self.assertTrue(clean[:6, 70:75].all())

    def test_small_edge_flecks_preserve_a_nearby_dot_and_solid_ink(self):
        ink = np.zeros((20, 92), np.uint8)
        ink[0, 9] = ink[0, 32] = 219
        ink[0, 51:53] = 255
        ink[7:15, 5:14] = ink[4:15, 31:34] = ink[6:15, 49:55] = 255
        clean = _print_segments._normalize(Image.fromarray(255-ink))
        ink[0, 9] = 0
        np.testing.assert_array_equal(clean, ink)

    def test_bottom_dust_can_share_columns_with_a_raised_digit(self):
        for y, h, expected in ((48, 1, False), (48, 2, True), (43, 1, True)):
            with self.subTest(y=y, height=h):
                ink = np.zeros((50, 90), np.uint8)
                ink[8:40, 4:32] = ink[3:22, 36:49] = 255
                ink[y:y+h, 37:40] = 180
                _print_segments._remove_fragments(ink)
                self.assertEqual(ink[y, 37] > 0, expected)
                self.assertTrue(ink[3:22, 36:49].all())

    def test_relative_heights_separate_an_inverse_from_subtraction(self):
        labels = ["T", "-", "1"]
        for low, expected in [(False, "T^{-1}"), (True, "T-1")]:
            boxes = [(2, 10, 23, 40), (24, 23, 42, 26), (45, 10, 57, 40)] if low else [
                (2, 10, 23, 40), (24, 8, 39, 10), (41, 2, 50, 20)]
            roles = _notation.roles(labels, boxes, 2, 38)
            self.assertEqual(_notation.compose(labels, roles, boxes, 2, 38), expected)
        self.assertTrue(_print_choice.accept("T-1", "T^{-1}", .99, gated=True))
        self.assertFalse(_print_choice.accept("T-1", "T^{-1}", .81, gated=True))

    def test_signed_index_and_binary_minus_have_different_axes(self):
        labels = ["E", "-", r"\Delta"]
        boxes = [(2, 1, 27, 27), (30, 29, 50, 33), (55, 21, 69, 37)]
        roles = _notation.roles(labels, boxes, 1, 36)
        self.assertEqual(_notation.compose(labels, roles, boxes, 1, 36), r"E_{-\Delta}")
        boxes[1] = (30, 14, 50, 18)
        self.assertEqual(_notation.roles(labels, boxes, 1, 36), ["", "", ""])

    def test_dotted_lower_index_can_be_taller_than_a_short_base(self):
        for top, expected in ((8, "_"), (0, "")):
            boxes = [(0, 0, 25, 15), (29, top, 37, top+19)]
            self.assertEqual(_notation.roles(["m", "i"], boxes, 0, top+19), ["", expected])

    def test_powered_operator_does_not_take_its_argument_as_nested_index(self):
        labels = ["c", "o", "s", "2", r"\omega", "n"]
        boxes = [(0, 10, 13, 28), (16, 9, 34, 28), (36, 10, 49, 28),
                 (52, 1, 65, 19), (74, 11, 93, 26), (98, 19, 114, 34)]
        levels = _notation.roles(labels, boxes, 1, 33)
        self.assertEqual(_notation.compose(labels, levels, boxes, 1, 33), r"\cos^{2}\omega_{n}")

    def test_square_top_n_needs_x_height_and_a_spaced_digit(self):
        for top, expected in ((9, "n"), (0, r"\Pi")):
            labels = ["s", "i", r"\Pi", "2"]
            boxes = [(0, 9, 13, 27), (15, 4, 23, 27), (26, top, 42, 27), (54, 0, 71, 27)]
            _print._function_case(labels, [.99]*4, boxes, {}, 27, fragment=True)
            self.assertEqual(labels[2], expected)

    def test_cracked_plus_needs_a_centred_dash_and_whole_glyph_evidence(self):
        boxes = ((0, 10, 15, 29), (22, 17, 29, 20), (30, 1, 57, 33))
        self.assertFalse(_print._broken_cross((22, 26, 29, 30), boxes[-1]))
        union = (22, 1, 57, 33)
        for glyph, expected in [("+", True), ("-", False), ("t", False)]:
            views = {boxes: {115}}
            data = {}
            for box, label in zip((*boxes, union), ["n", ".", "+", glyph], strict=True):
                row = np.zeros(len(_print.LABELS))
                row[_print.LABELS.index(label)] = .99
                data[box] = row, None
            _print._repair(None, np.zeros((34, 58), np.uint8), views, data, fragment=True)
            self.assertEqual((boxes[0], union) in views, expected)

    def test_tight_signed_powers_follow_the_height_of_the_next_factor(self):
        labels = ["t", "-", "1/2", "e", "-", "t", "d", "t"]
        boxes = [(2, 10, 12, 32), (14, 18, 34, 22), (36, 3, 63, 28), (63, 13, 78, 31),
                 (79, 18, 99, 21), (101, 8, 109, 27), (123, 6, 142, 32), (142, 11, 152, 34)]
        roles = _notation.roles(labels, boxes, 3, 31)
        self.assertEqual(roles, ["", "^", "^", "", "^", "^", "", ""])
        self.assertEqual(_notation.compose(labels, roles, boxes, 3, 31, field=True), "t^{-1/2}e^{-t}dt")
        # A horizontal difference uses a full-sized operand.
        boxes[2] = (36, 9, 63, 34)
        boxes[5] = (101, 11, 111, 34)
        self.assertEqual(_notation.roles(labels, boxes, 6, 28), [""]*len(labels))

    def test_relative_parenthesis_size_separates_a_call_in_a_power(self):
        labels = ["[", "v", "]", r"\varphi", "(", "x", ")"]
        boxes = [(1, 2, 12, 46), (15, 13, 34, 35), (38, 2, 49, 46), (57, 9, 71, 29),
                 (83, 2, 91, 22), (93, 6, 110, 23), (112, 7, 118, 24)]
        roles = _notation.roles(labels, boxes, 2, 44)
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 44), r"[v]^{\varphi(x)}")
        boxes[3:] = [(57, 12, 76, 43), (83, 4, 93, 44), (95, 14, 115, 35), (117, 4, 127, 44)]
        self.assertEqual(_notation.roles(labels, boxes, 2, 44), [""]*len(labels))

    def test_slash_follows_the_raised_figures_only(self):
        labels = list("4x3/2")
        for drop, expected in ((0, "4x^{3/2}"), (14, "4x^{3}/2")):
            boxes = [(0, 10, 16, 36), (16, 17, 35, 36), (37, 4, 50, 23),
                     (52, drop, 63, 25+drop), (68, 5+drop, 80, 22+drop)]
            roles = _notation.roles(labels, boxes, 0, 36+drop)
            self.assertEqual(_notation.compose(labels, roles, boxes, 0, 36+drop), expected)

    def test_fractional_powers_with_letters_respect_the_delimiter_baseline(self):
        labels = list("(u+k)m/n")
        for drop, expected in ((0, "(u+k)^{m/n}"), (10, "(u+k)m/n")):
            boxes = [(1, 4, 12, 47), (15, 15, 40, 36), (49, 10, 78, 40), (88, 3, 110, 36),
                     (113, 5, 123, 47), (126, 10+drop, 142, 29+drop), (144, 6+drop, 151, 29+drop),
                     (153, 10+drop, 167, 30+drop)]
            roles = _notation.roles(labels, boxes, 3, 44)
            self.assertEqual(_notation.compose(labels, roles, boxes, 3, 44), expected)

    def test_raised_ratio_with_a_greek_denominator(self):
        labels = ["x", "p", "/", r"\alpha", ","]
        boxes = [(3, 14, 27, 35), (28, 7, 44, 28), (46, 3, 54, 28), (55, 8, 68, 28), (71, 30, 79, 43)]
        roles = _notation.roles(labels, boxes, 3, 40)
        self.assertEqual(_notation.compose(labels, roles, boxes, 3, 40), r"x^{p/\alpha},")
        labels[3] = "0"
        self.assertNotEqual(_notation.roles(labels, boxes, 3, 40)[2], "^")

    def test_faint_rising_stroke_has_to_be_inside_a_run(self):
        boxes = [(1, 7, 17, 28), (19, 19, 21, 27), (22, 3, 27, 17), (28, 8, 41, 28)]
        self.assertIn((1, 2, (19, 3, 27, 28), "/"), list(_print._broken_type(boxes)))
        self.assertFalse(any(cut[-1] == "/" for cut in _print._broken_type(boxes[:3])))

    def test_single_missing_operand_requires_an_intact_left_side(self):
        self.assertTrue(_print_choice.accept("x=", "x=1", .98, gated=True))
        self.assertTrue(_print_choice.accept("A+n=", r"A+n=\nu", .99, gated=True))
        self.assertFalse(_print_choice.accept("x=", "x=1", .90, gated=True))
        self.assertFalse(_print_choice.accept("x=", "y=1", .99, gated=True))

    def test_x_versus_chi_needs_a_full_digit_and_shared_baseline(self):
        ink = np.full((40, 100), 255, dtype=np.uint8)
        ink[10:30, 2:19] = 0
        ink[12:14, 32:51] = ink[20:22, 32:51] = 0
        ink[1:30, 65:82] = 0
        self.assertTrue(_alphabet._baseline_x(Image.fromarray(ink), r"\chi=0", "x=0"))
        self.assertFalse(_alphabet._baseline_x(Image.fromarray(ink), r"\chi=2", "x=0"))
        ink[30:38, 4:6] = 0
        self.assertFalse(_alphabet._baseline_x(Image.fromarray(ink), r"\chi=0", "x=0"))

    def test_normalize_case_only_inside_function_at_x_height(self):
        boxes = [(i*20, 6, i*20+15, 26) for i in range(6)]
        for start, expected in [(6, "y=sinx"), (0, "y=Sinx")]:
            labels = list("y=Sinx")
            boxes[2] = (40, start, 55, 26)
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index("s")] = .1
            _print._function_case(labels, [.90]*6, boxes, {boxes[2]: (row, None)}, 26)
            self.assertEqual("".join(labels), expected)

    def test_relation_uses_descenders_to_check_letter_case(self):
        labels = list("X=y")
        boxes = [(2, 5, 17, 25), (22, 10, 38, 17), (45, 5, 61, 34)]
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("x")] = .01
        data = {boxes[0]: (row, None)}
        _print._baseline_case(labels, [.98]*3, boxes, data)
        self.assertEqual(labels, list("x=y"))
        boxes[2] = (45, 11, 61, 34)
        labels[0] = "X"
        _print._baseline_case(labels, [.98]*3, boxes, data)
        self.assertEqual(labels, list("X=y"))

    def test_function_case_keeps_real_zero(self):
        boxes = [(i*20, 6, i*20+15, 26) for i in range(6)]
        row = np.zeros(len(_print.LABELS))
        for prob, expected in ((.22, "y=cosx"), (.01, "y=c0sx")):
            row[_print.LABELS.index("o")] = prob
            labels = list("y=c0sx")
            _print._function_case(labels, [.8]*6, boxes, {boxes[3]: (row, None)}, 26)
            self.assertEqual("".join(labels), expected)

    def test_numeric_argument_cannot_excuse_an_unmarked_index(self):
        labels = list("y=cOs2x")
        boxes = [(i*20, 7, i*20+15, 26) for i in range(len(labels))]
        boxes[5] = (104, 0, 119, 26)
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("o")] = .15
        _print._function_case(labels, [.85]*7, boxes, {boxes[3]: (row, None)}, 26)
        def compose():
            return _notation.compose(labels, [""]*7, boxes, 0, 26)
        self.assertEqual(compose(), r"y=\cos2x")
        labels[2:5] = list("cot")
        self.assertEqual(compose(), r"y=\cot2x")
        labels[2:5] = list("x+y")
        self.assertIsNone(compose())

    def test_tucked_short_letter_needs_a_prior_index_on_the_same_capital(self):
        labels = list("A1=Am")
        boxes = [(0, 3, 26, 32), (27, 21, 40, 39), (46, 16, 69, 23),
                 (76, 3, 102, 32), (103, 19, 125, 33)]
        for letter, expected in (("A", "_"), ("B", "")):
            labels[0] = letter
            self.assertEqual(_notation.roles(labels, boxes, 3, 36)[-1], expected)

    def test_two_touching_digits_need_neighbours_at_the_same_print_height(self):
        def guess(c, strength):
            scores = np.zeros(len(_print.LABELS))
            scores[_print.LABELS.index(c)] = strength
            return scores, None
        a, b = (18, 1, 35, 27), (35, 1, 51, 27)
        joined, first = (18, 1, 51, 27), (0, 1, 16, 27)
        for label, top, ok in [("3", 1, True), ("p", 1, False), ("3", 8, False)]:
            end = (54, top, 70, 27)
            data = {a: guess("0", .99), b: guess("6", .99), joined: guess(r"\omega", .6),
                    first: guess("8", .99), end: guess(label, .99)}
            views = {(first, joined, end): {100}}
            with patch.object(_print, "_cuts", return_value=[(a, b)]):
                _print._unjoin(None, np.zeros((28, 72), np.uint8), views, data, fragment=True)
            self.assertEqual((first, a, b, end) in views, ok)

    def test_decimal_dots_do_not_consume_a_final_period(self):
        labels = list("x=0,15....,")
        boxes = [(i*17, 0, i*17+14, 23) if i < 6 else (i*17, 19, i*17+4, 24)
                 for i in range(len(labels))]
        self.assertEqual(_notation.compose(labels, [""]*11, boxes, 0, 24), r"x=0,15\ldots,")
        self.assertEqual(_notation.compose(labels[:-1], [""]*10, boxes[:-1], 0, 24), r"x=0,15\ldots.")

    def test_function_checks_spacing_and_plain_italic_alternative(self):
        boxes = [(2, 4, 17, 24), (23, 10, 36, 18), (42, 4, 56, 24),
                 (57, 4, 71, 24), (72, 4, 86, 24), (92, 4, 110, 31)]
        row = np.zeros(len(_print.LABELS))
        data = {boxes[3]: (row, None)}
        for gap, expected in [(6, "x=cosy"), (1, "x=c0sy")]:
            boxes[5] = (86+gap, 4, 110, 31)
            labels = list("x=c0sy")
            _print._function_case(labels, [.99]*6, boxes, data, 27)
            self.assertEqual("".join(labels), expected)
        labels = ["x", "=", "s", r"\mathfrak{i}", "n", "y"]
        row[_print.LABELS.index("i")] = .12
        _print._function_case(labels, [.88]*6, boxes, data, 27)
        self.assertEqual("".join(labels), "x=siny")

    def test_heavy_equals_needs_two_bars_a_gap_and_a_shared_axis(self):
        ink = np.zeros((24, 58), dtype=np.uint8)
        args = (ink, (1, 2, 17, 22), (22, 8, 36, 16))
        other = (41, 2, 57, 22)
        ink[8:16, 22:36] = 255
        self.assertFalse(_print._filled_equals(*args, other))
        ink[11:13, 22:26] = 0
        self.assertTrue(_print._filled_equals(*args, other))
        self.assertFalse(_print._filled_equals(*args, (41, 9, 57, 24)))
        ink[14:16, 22:30] = 0
        self.assertFalse(_print._filled_equals(*args, other))

    def test_norm_requires_an_even_number_of_paired_vertical_strokes(self):
        labels = list("|[x||=||y|]")
        boxes = []
        x = 0
        for c in labels:
            w = 3 if c in "|[]" else 16
            boxes.append((x, 0, x+w, 36))
            x += w+3
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("|")] = .20
        scores = {box: (row, None) for box in boxes}
        incomplete = labels[:-2]
        _print._norm_bars(incomplete, [.8]*len(incomplete), boxes[:-2], scores, 36)
        self.assertEqual(incomplete, labels[:-2])
        _print._norm_bars(labels, [.8]*len(labels), boxes, scores, 36)
        self.assertEqual("".join(labels), "||x||=||y||")
        self.assertEqual(_notation.compose(labels, [""]*len(labels), boxes, 0, 36), r"\|x\|=\|y\|")

    def test_subtraction_returns_to_baseline_after_norm_power(self):
        boxes = [(0, 6, 3, 39), (6, 6, 9, 39), (13, 13, 31, 33),
                 (35, 6, 38, 39), (41, 6, 44, 39), (48, 2, 58, 19),
                 (75, 17, 100, 25), (115, 2, 131, 30)]
        labels = list("||x||2-2")
        roles = _notation.roles(labels, boxes, 2, 43)
        self.assertEqual(roles[-3:], ["^", "", ""])
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 43), r"\|x\|^{2}-2")

    def test_raised_derivative_and_numerical_indices(self):
        boxes = [(0, 10, 17, 34), (19, 1, 23, 18), (24, 4, 33, 15), (35, 1, 39, 18)]
        labels = list("u(n)")
        roles = _notation.roles(labels, boxes, 1, 33)
        self.assertEqual(_notation.compose(labels, roles, boxes, 1, 33), "u^{(n)}")
        for chars in (list("100"), [r"\alpha", "+", "1"], list("n-k+1"), list("-tA")):
            self.assertTrue(_notation._index(chars))
        for chars in (list("n+"), list("n++1"), list("(k"), list("word")):
            self.assertFalse(_notation._index(chars))

    def test_overlapping_script_rows_are_read_one_level_at_a_time(self):
        ink = np.zeros((50, 56), np.uint8)
        body = (2, 16, 18, 36)
        lower = [(20, 30, 28, 48), (30, 29, 39, 48)]
        upper = [(22, 2, 27, 22), (31, 5, 44, 23), (49, 3, 53, 22)]
        for x, y, end, stop in [body, *lower, *upper]:
            ink[y:stop, x:end] = 220
        # A detached dot belongs to its lower stem, not the raised k.
        ink[32:35, 30:39] = 0
        boxes = (body, *lower, *upper)
        self.assertIn(boxes, _print_segments._views(ink))
        labels = list("cij(k)")
        roles = _notation.roles(labels, boxes, 2, 46)
        self.assertEqual(roles, ["", "_", "_", "^", "^", "^"])
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 46), "c_{ij}^{(k)}")
        ink[17:40, 23:26] = 220
        self.assertNotIn(boxes, _print_segments._views(ink))

    def test_detached_hook_stays_with_the_lowered_dotted_letter(self):
        image = np.zeros((40, 35), bool)
        image[:28, :24] = True
        image[36:, 22:24] = True
        image[23:, 25:34] = True
        image[17:21, 30:] = True
        boxes = _print_segments._separate(image)
        self.assertEqual(boxes, [[0, 0, 24, 28], [22, 17, 35, 40]])
        self.assertEqual(_notation.roles(["B", "j"], boxes, 0, 40), ["", "_"])
        image[17:21, 30:] = False
        self.assertNotEqual(_print_segments._separate(image), boxes)

    def test_equivalence_requires_three_full_width_strokes(self):
        ink = np.zeros((17, 36), np.uint8)
        box = (0, 0, 36, 17)
        ink[:3, :] = ink[7:10, :] = ink[-3:, :] = 255
        self.assertTrue(_print_segments._three_bars(ink, box))
        scores = np.zeros(len(_print.LABELS))
        scores[_print.LABELS.index("=")] = .50
        scores[_print.LABELS.index(r"\Leftarrow")] = .45
        data = {box: (scores, None)}
        mark = _print._stacked(None, ink, [(box,)], data)[box]
        self.assertEqual(mark[0], r"\equiv")
        self.assertGreaterEqual(mark[1], .90)
        ink[7:10, 8:] = 0
        self.assertFalse(_print_segments._three_bars(ink, box))
        self.assertNotIn(box, _print._stacked(None, ink, [(box,)], data))
        ink[7:10, :] = 0
        self.assertFalse(_print_segments._three_bars(ink, box))

    def test_small_single_prime_must_be_continuous_and_slanted(self):
        ink = np.zeros((28, 42), np.uint8)
        ink[2:6, 32:35] = ink[6:9, 31:34] = ink[9:11, 30:33] = 255
        box = (30, 2, 35, 11)
        self.assertEqual(_print_segments._primes(ink, box, False), "'")
        # A detached dot on an i is distinct even at a very small pitch.
        ink[5, 32:35] = 0
        self.assertIsNone(_print_segments._primes(ink, box, False))
        ink[2:11, 30:35] = 255
        self.assertIsNone(_print_segments._primes(ink, box, False))

    def test_fragments_of_omega_must_not_consume_full_size_parentheses(self):
        boxes = ((2, 2, 15, 18), (16, 3, 24, 19), (28, 13, 42, 21))
        whole = (2, 2, 24, 19)
        for height, expected in ((29, True), (21, False)):
            views = {boxes: {80}}
            ink = np.zeros((height, 43), np.uint8)
            samples = [(boxes[0], "0"), (boxes[1], ")"), (boxes[2], "n"), (whole, r"\omega")]
            data = {}
            for b, c in samples:
                row = np.zeros(len(_print.LABELS))
                row[_print.LABELS.index(c)] = .995
                data[b] = row, None
            _print._repair(None, ink, views, data)
            self.assertEqual((whole, boxes[2]) in views, expected)

    def test_prime_heads_can_be_one_pixel_wider(self):
        ink = np.zeros((44, 18), np.uint8)
        for y in range(12):
            for x in (0, 7):
                start = x+(11-y)//4
                ink[y, start:start+(5 if y < 4 else 3)] = 255
        self.assertEqual(_print_segments._primes(ink, (0, 0, 15, 12), False), "''")
        ink[6, 1:6] = 255
        self.assertIsNone(_print_segments._primes(ink, (0, 0, 15, 12), False))

    def test_overhanging_double_prime_above_an_index_and_plus(self):
        ink = np.zeros((50, 36), np.uint8)
        for y in range(14):
            for x in (0, 8):
                start = x+(13-y)//3
                ink[y, start:start+6-y//4] = 255
        upper = (0, 0, 18, 14)
        ink[28:31, 4:8] = ink[34:, 2:8] = 255
        ink[30:, 24:27] = ink[39:42, 16:] = 255
        self.assertEqual(_print_segments._primes(ink, upper, False), "''")
        # The second prime overlaps the left edge of + in projection.
        pair = _print_segments._script_pair(ink > 0, 11, 40, extended=True)
        self.assertEqual(pair, [list(upper), [2, 28, 8, 50], [16, 30, 36, 50]])
        self.assertIsNone(_print_segments._script_pair(ink > 0, 11, 40))
        ink[4:7, 5:14] = 255
        self.assertIsNone(_print_segments._script_pair(ink > 0, 11, 40, extended=True))

    def test_prime_precedes_the_complete_lower_index_on_a_descender(self):
        labels = ["Q", "''", "i", "+", "1"]
        start = [(2, 14, 30, 51), (30, 2, 47, 16), (31, 29, 42, 51)]
        for tail, text in [([(46, 34, 66, 53), (70, 30, 80, 51)], "Q''_{i+1}"),
                           ([(50, 18, 81, 46), (90, 14, 105, 46)], "Q''_{i}+1")]:
            boxes = start + tail
            levels = _notation.roles(labels, boxes, 2, 51)
            self.assertEqual(_notation.compose(labels, levels, boxes, 2, 51), text)

    def test_triple_prime_requires_distinct_slanted_strokes(self):
        ink = np.zeros((42, 30), np.uint8)
        box = (2, 0, 22, 15)
        for y in range(15):
            for x in (2, 8, 14):
                first = x+(14-y)//3
                ink[y, first:first+3] = 255
        self.assertEqual(_print_segments._primes(ink, box, False), "'''")
        for label in ("n", "m", "R"):
            scores = np.zeros(len(_print.LABELS))
            scores[_print.LABELS.index(label)] = .99
            with patch.object(_print, "_classify", return_value={}):
                self.assertEqual(_print._stacked(None, ink, {(box,): {85}}, {box: (scores, None)}), {})
        ink[1, 7:20] = 120
        self.assertIsNone(_print_segments._primes(ink, box, False))
        ink[3:9, 2:22] = 255
        self.assertIsNone(_print_segments._primes(ink, box, False))
        for count in (2, 3, 4):
            labels = list("F" + "'"*count + "(t)")
            boxes = [(j*12, 0, j*12+10, 12 if c == "'" else 30) for j, c in enumerate(labels)]
            roles = _notation.roles(labels, boxes, 0, 30)
            self.assertEqual(_notation.compose(labels, roles, boxes, 0, 30),
                             "".join(labels) if count <= 3 else None)

    def test_packaged_classifier_and_feature_map(self):
        items = [np.full((12, 8), 128, np.uint8), np.eye(15, dtype=np.uint8)*255]
        scores, features = self.reader.model.predict(items)
        self.assertEqual(scores.shape, (2, len(_print.LABELS)))
        np.testing.assert_allclose(scores.sum(axis=1), 1., atol=1e-5)
        self.assertEqual(features.shape[0], 2)
        self.assertTrue(np.all(np.linalg.norm(features, axis=1) > 0))

    def test_complete_formula_on_grey_paper(self):
        for name, reference in [("compact-5", "(A_{1},s_{1})"),
                                ("compact-7", "(S^{3},K_{2}),"),
                                ("marks-02", r"K^{\ast}"),
                                ("inline-expressions-3", "i+j>0.")]:
            with self.subTest(name=name), Image.open(DATA / (name + ".png")) as im:
                grey = im.convert("L").point(lambda x: 30 + .65*x)
                match = self.reader.read(grey)
                self.assertIsNotNone(match)
                self.assertEqual(match[0], reference)
                self.assertTrue(.8 < match[1] <= 1)

    def test_blank_low_contrast_and_extreme_sizes(self):
        for size in [(10, 4), (30, 20), (600, 11), (60, 300)]:
            image = Image.new("L", size, 205)
            self.assertIsNone(self.reader.read(image))
            image.putpixel((1, 1), 180)
            self.assertIsNone(self.reader.read(image))

    def test_overlapping_projections_and_diagonal_connectivity(self):
        mask = np.zeros((14, 14), bool)
        mask[:9, :9] = np.eye(9, dtype=bool)
        mask[10:, 8:12] = True
        self.assertEqual(_print_segments._islands(mask), [[0, 0, 9, 9], [8, 10, 12, 14]])
        mask[9, 8] = True
        self.assertEqual(_print_segments._islands(mask), [[0, 0, 12, 14]])
        # Two runs merge on the last row, including their earlier bounds.
        mask[:] = False
        mask[:8, 1] = mask[2:8, 6] = mask[7, 1:7] = True
        self.assertEqual(_print_segments._islands(mask), [[1, 0, 7, 8]])

    def test_inequality_bar_and_dots_survive_noise_removal(self):
        im = np.full((28, 62), 255, np.uint8)
        im[:4, 8:12] = im[:4, 50:54] = 0
        im[8:24, 8:12] = im[8:24, 50:54] = 0
        im[10:20, 20:42] = im[-1, 20:42] = 0
        np.testing.assert_array_equal(_print._normalize(Image.fromarray(im)), 255-im)

    def test_overline_spans_a_whole_expression(self):
        with Image.open(DATA / "compact-5.png") as original:
            im = original.convert("L")
        crop = Image.new("L", (im.width, im.height+7), 255)
        crop.paste(im, (0, 7))
        crop.paste(0, (0, 1, im.width, 4))
        self.assertEqual(self.reader.read(crop)[0], r"\overline{(A_{1},s_{1})}")
        ink = _print._normalize(crop)
        ink[1:4, :im.width//3] = 0
        self.assertIsNone(_print_segments._overline(ink))

    def test_streak_must_span_several_bases(self):
        ink = np.zeros((32, 140), np.uint8)
        ink[5:24, 5:18] = ink[5:21, 28:50] = ink[5:32, 85:99] = 250
        ink[29, 4:51] = 145
        _print_segments._remove_streak(ink)
        self.assertFalse(ink[29, 4:51].any())
        self.assertTrue(ink[31, 85:99].all())
        self.assertTrue(ink[23, 5:18].all())

    def test_removing_fraction_bar_preserves_the_bottom_of_an_index(self):
        ink = np.zeros((52, 220), np.uint8)
        ink[4:38, 5:29] = ink[5:38, 82:101] = ink[25:45, 36:44] = 255
        body = ink.copy()
        ink[47:50, 2:214] = 255
        _print_segments._remove_streak(ink)
        np.testing.assert_array_equal(ink, body)

    def test_small_baseline_letters_in_a_word_are_not_indices(self):
        labels = list("for")
        boxes = [(0, 0, 8, 16), (8, 5, 18, 16), (20, 6, 26, 16)]
        roles = _notation.roles(labels, boxes, 0, 16)
        self.assertIsNone(_notation.compose(labels, roles, boxes, 0, 16))
        lower = [boxes[0], (8, 12, 18, 23), (20, 13, 26, 23)]
        roles = _notation.roles(labels, lower, 0, 23)
        self.assertEqual(_notation.compose(labels, roles, lower, 0, 23), "f_{or}")

    def test_detached_noise_leaves_the_prime_and_trailing_stop(self):
        ink = np.zeros((60, 120), np.uint8)
        ink[11:50, 5:32] = 255
        ink[30:57, 34:50] = 255
        ink[52:56, 9:13] = ink[51:56, 53:58] = 255
        for y in range(22):
            ink[4+y, 30+y//2:32+y//2] = 255  # scratch
            ink[4+y, 80-y//2:82-y//2] = 255  # a prime
        _print_segments._remove_fragments(ink)
        self.assertFalse(ink[52:56, 9:13].any())
        self.assertTrue(ink[51:56, 53:58].all())
        self.assertFalse(ink[4:10, 28:35].any())
        self.assertTrue(ink[4:10, 70:85].any())

    def test_reject_incomplete_and_textual_layouts(self):
        for parts in ["abc=q", "(x+y", "x+", "()", "x_{", "to", "A,,B", "x=?)"]:
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(parts))]
            self.assertIsNone(_notation.compose(list(parts), [""]*len(parts), boxes, 0, 30))

    def test_word_before_a_range_is_not_a_subscript(self):
        boxes = [(2, 2, 16, 29), (14, 10, 32, 30), (32, 10, 45, 29), (63, 2, 72, 30),
                 (91, 13, 111, 24), (135, 2, 147, 29)]
        for word in ["for", "fOr", "f0r"]:
            self.assertIsNone(_notation.compose(list(word+"i=1"), ["", "_", "_", "", "", ""], boxes, 2, 28))
        self.assertEqual(_notation.compose(list("i=1"), [""]*3, boxes[3:], 2, 28), "i=1")

    def test_small_overbar_allows_rounding_to_an_integral_gap(self):
        ink = np.zeros((34, 27), np.uint8)
        ink[:4] = ink[7:, 2:22] = 255
        self.assertEqual(_print_segments._bands(ink, (0, 0, 27, 34)),
                         ("bar", (0, 0, 27, 4), (2, 7, 22, 34)))
        ink[6, 2:22] = 255
        self.assertIsNone(_print_segments._bands(ink, (0, 0, 27, 34)))

    def test_circumflex_above_an_operand_requires_two_feet_and_a_peak(self):
        im = Image.new("L", (20, 40))
        draw = ImageDraw.Draw(im)
        draw.line([(5, 7), (11, 0), (17, 7)], fill=255, width=3)
        draw.rectangle((0, 12, 19, 39), fill=255)
        box = (0, 0, 20, 40)
        ink = np.array(im)
        kind, upper, lower = _print_segments._bands(ink, box)
        self.assertEqual(kind, "hat")
        base = np.zeros(len(_print.LABELS))
        base[_print.LABELS.index("y")] = 1.
        data = {part: (base, None) for part in (upper, lower, box)}
        self.assertEqual(_print._stacked(None, ink, [(box,)], data)[box],
                         (r"\hat{y}", 1., lower))
        # A broken bar, a single diagonal, and a dot do not qualify.
        for mark in (((4, 4), (16, 4)), ((4, 7), (13, 0)), ((9, 3), (10, 4))):
            draw.rectangle((0, 0, 19, 11), fill=0)
            draw.line(mark, fill=255, width=3)
            draw.point((10, 5), fill=0)
            parts = _print_segments._bands(np.array(im), box)
            self.assertTrue(parts is None or parts[0] != "hat")

    def test_nested_index_and_adjacent_superscript(self):
        boxes = [(2, 3, 21, 31), (23, 25, 41, 37), (42, 33, 48, 42), (49, 3, 60, 19)]
        labels = ["h", "w", "1", "2"]
        roles = _notation.roles(labels, boxes, 3, 39)
        self.assertEqual(roles, ["", "_", "__", "^"])
        self.assertEqual(_notation.compose(labels, roles, boxes, 3, 39), "h_{w_{1}}^{2}")

    def test_dot_on_an_index_can_descend_below_a_lowercase_subscript(self):
        boxes = [(2, 11, 18, 52), (21, 0, 32, 21), (24, 33, 47, 48), (49, 43, 59, 63)]
        labels = [r"\beta", "i", "m", "i"]
        roles = _notation.roles(labels, boxes, 0, 63)
        self.assertEqual(roles, ["", "^", "_", "__"])
        self.assertEqual(_notation.compose(labels, roles, boxes, 0, 63), r"\beta^{i}_{m_{i}}")
        # A second letter on the same baseline remains a flat index.
        boxes[-1] = (49, 31, 59, 50)
        self.assertEqual(_notation.roles(labels, boxes, 0, 52), ["", "^", "_", "_"])

    def test_dotted_stem_needs_two_islands(self):
        ink = np.zeros((20, 10), dtype=np.uint8)
        ink[0:4, 6:10] = ink[7:, 2:6] = 255
        self.assertTrue(_print._dot_over_stem(ink))
        ink[4:8, 4:8] = 255
        self.assertFalse(_print._dot_over_stem(ink))
        ink[0:7] = 0
        self.assertFalse(_print._dot_over_stem(ink))

    def test_scripts_beside_a_long_descender_allow_pixel_rounding(self):
        mask = np.zeros((47, 10), dtype=bool)
        mask[:20, 2:9] = mask[28:, 1:8] = True
        self.assertEqual(_print_segments._script_pair(mask, 11, 52),
                         [[1, 28, 8, 47], [2, 0, 9, 20]])
        self.assertIsNone(_print_segments._script_pair(mask, 12, 53))

    def test_coefficient_in_a_field_needs_two_aligned_factors(self):
        labels = ["m", "3", r"\pi"]
        boxes = [(0, 10, 20, 28), (25, 1, 40, 28), (42, 12, 60, 28)]
        self.assertEqual(_notation.compose(labels, [""]*3, boxes, 1, 27, field=True), r"m3\pi")
        self.assertIsNone(_notation.compose(labels, [""]*3, boxes, 1, 27))
        boxes[1] = (25, 17, 40, 33)
        self.assertIsNone(_notation.compose(labels, [""]*3, boxes, 1, 32, field=True))

    def test_fraction_cut_needs_the_diagonal_and_both_digits(self):
        y, x = np.indices((26, 26))
        ink = np.zeros_like(y, dtype=np.uint8)
        ink[abs(x+y-25) <= 1] = 255
        ink[:14, 2:6] = 255
        self.assertIsNone(_print_segments._slashed_pair(ink, (0, 0, 26, 26)))
        ink[11:, 18:25] = 255
        left, right = _print_segments._slashed_pair(ink, (0, 0, 26, 26))
        self.assertEqual(left.shape, (14, 4))
        self.assertEqual(right.shape, (15, 7))
        ink[abs(x+y-25) <= 1] = 0
        self.assertIsNone(_print_segments._slashed_pair(ink, (0, 0, 26, 26)))

    def test_diagonal_fractions_follow_their_base(self):
        boxes = [(2, 3, 23, 32), (20, 33, 39, 35), (43, 19, 69, 46)]
        labels = ["J", "-", "3/4"]
        roles = _notation.roles(labels, boxes, 3, 43)
        self.assertEqual(roles, ["", "_", "_"])
        self.assertEqual(_notation.compose(labels, roles, boxes, 3, 43), "J_{-3/4}")
        boxes[1] = (28, 17, 39, 20)
        self.assertEqual(_notation.roles(labels, boxes, 3, 43), ["", "", ""])
        boxes = [(2, 16, 22, 35), (25, 2, 52, 27)]
        roles = _notation.roles(["x", "2/5"], boxes, 2, 33)
        self.assertEqual(roles, ["", "^"])
        self.assertEqual(_notation.compose(["x", "2/5"], roles, boxes, 2, 33), "x^{2/5}")
        self.assertFalse(_notation._index(["2/"]))
        self.assertFalse(_notation._index(["/5"]))

    def test_power_inside_an_exponent_needs_two_displacements(self):
        labels = list("e-u2")
        boxes = [(2, 15, 17, 34), (18, 19, 38, 22), (40, 14, 56, 29), (58, 2, 67, 19)]
        roles = _notation.roles(labels, boxes, 2, 32)
        self.assertEqual(roles, ["", "^", "^", "^^"])
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 32), "e^{-u^{2}}")
        boxes[2] = (40, 15, 56, 34)
        roles = _notation.roles(labels, boxes, 2, 32)
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 32), "e-u^{2}")

    def test_short_digit_can_drop_by_just_one_pixel(self):
        labels = [r"\alpha", "2"]
        for digit, expected in [((11, 1, 17, 11), "_"), ((11, 0, 17, 8), "")]:
            boxes = [(1, 0, 10, 8), digit]
            self.assertEqual(_notation.roles(labels, boxes, 0, digit[3]), ["", expected])

    def test_descender_and_true_subscript(self):
        labels = ["C", r"\gamma"]
        for y, role in [(9, ""), (12, "_")]:
            boxes = [(2, 2, 16, 17), (16, y, 25, y+12)]
            self.assertEqual(_notation.roles(labels, boxes, 2, y+10), ["", role])

    def test_separated_lists_and_brackets(self):
        for labels, text in [([r"\alpha", ",", r"\beta", ",", r"\gamma"], r"\alpha,\beta,\gamma"),
                             (list("A,B,"), "A,B,"), (list("|W|"), "|W|"),
                             (list("dx=[A(z)dz]x"), "dx=[A(z)dz]x"),
                             (list("A,B,,C"), None), (list("|W"), None),
                             (list("A2"), None), (list("()"), None)]:
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(labels))]
            roles = _notation.roles(labels, boxes, 0, 30)
            self.assertEqual(_notation.compose(labels, roles, boxes, 0, 30), text)

    def test_accent_geometry_and_dotted_letter(self):
        ink = np.zeros((30, 18), np.uint8)
        ink[1:4, 4:14] = 255
        ink[11:, 1:17] = 255
        box = (0, 0, 18, 30)
        self.assertEqual(_print._bands(ink, box), ("bar", (4, 1, 14, 4), (1, 11, 17, 30)))
        ink[1:4] = 0
        ink[1:4, 8:11] = 255
        kind, upper, lower = _print._bands(ink, box)
        self.assertEqual(kind, "dot")

        def confident(label):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(label)] = 1.
            return row, None

        data = {upper: confident("."), lower: confident("J"), box: confident("j")}
        self.assertEqual(_print._stacked(None, ink, [(box,)], data), {})

    def test_small_scan_retries_only_for_strong_structured_print(self):
        image = Image.new("L", (65, 20), 255)
        image.paste(0, (5, 6, 14, 17))
        for result, larger, expected in [
                (None, ("X_{1}", .99), ("X_{1}", .99)),
                (None, ("X_{1}", .92), None),
                (None, ("X,", .99), None),
                (("X_{1}", .75), ("X_{7}", .99), ("X_{1}", .75)),
                (("X_{1}", .77), ("X_{1}", .99), ("X_{1}", .99))]:
            with patch.object(self.reader, "_vote", side_effect=[result, larger]) as vote:
                self.assertEqual(self.reader.read(image), expected)
                self.assertEqual(vote.call_args.args[0].size, (130, 40))
        with patch.object(self.reader, "_vote", return_value=("x_{2}", .96)) as vote:
            self.assertEqual(self.reader.read(image), ("x_{2}", .96))
            vote.assert_called_once()
        with patch.object(self.reader, "_vote", side_effect=[None, ("X_{1}'", .99)]):
            self.assertIsNone(self.reader.read(image, hint="X_{1}''"))
        with patch.object(self.reader, "_vote", return_value=None) as vote:
            self.assertIsNone(self.reader.read(image.resize((46, 14))))
            vote.assert_called_once()

    def test_second_pitch_only_for_uncertain_native_scan(self):
        image = Image.new("L", (84, 48), 255)
        with patch.object(self.reader, "_vote", side_effect=[None, ("X_{1}", .99)]) as vote:
            self.assertEqual(self.reader.read(image), ("X_{1}", .99))
            self.assertEqual(vote.call_args.args[0].size, (42, 24))
        with patch.object(self.reader, "_vote", return_value=("A_{1}", .97)) as vote:
            self.assertEqual(self.reader.read(image), ("A_{1}", .97))
            vote.assert_called_once()

    def test_book_retry_checks_the_native_pixels_before_changing_a_script(self):
        image = Image.new("L", (84, 48), 255)
        small = ("w_{r}+1", .986)
        native = ("w_{r+1}", .998)
        for check, expected in [(native, None), (("w_{r+1}", .9), small), (small, small), (None, small)]:
            with patch.object(self.reader, "_vote", side_effect=[None, small, check]) as vote:
                self.assertEqual(self.reader.read(image, book=object()), expected)
                self.assertEqual(vote.call_args.args, (image, None))

    def test_competing_readings_and_single_threshold(self):
        with patch.object(self.reader, "candidates") as predictions:
            predictions.return_value = [("A_{1}", [.99, .98], {80})]
            self.assertIsNone(self.reader.read(None, book=object()))
            predictions.return_value = [("A_{1}", [.99, .98], {80, 110}),
                                        ("A_{l}", [.99, .99], {66, 78})]
            self.assertIsNone(self.reader.read(None, book=object()))

    def test_verified_short_script_and_font_are_protected(self):
        for original, alternate in [("g^{ab},", r"g^{\phi},"), ("Q^{n}", "Q'^{l}"),
                                    ("E_{i}", "E_{l}"), ("Q^{n}", r"\varrho^{n}"),
                                    (r"\alpha<\gamma", r"\alpha<\chi"),
                                    ("G(a)", r"G(\alpha)"), (r"\mathbb{C}^{2}", "C^{2}")]:
            self.assertFalse(_print_choice.accept(original, alternate, .999, gated=True))
        self.assertTrue(_print_choice.accept("a_{2}", r"\alpha_{2}", .999, gated=True))
        self.assertTrue(_print_choice.accept("A_{2}", "A_{2},", .99, gated=True))
        self.assertFalse(_print_choice.accept("", "t_{o}", .99, gated=False))
        self.assertFalse(_print_choice.accept("L_{j}", "L_{3}", .999, gated=True, original_confidence=.75))

    def test_printed_recovery_keeps_original_among_alternatives(self):
        reader = Reader()._reader
        script = {"math": .99, "readings": [{"text": "A_{2}", "confidence": .89}]}
        with Image.open(DATA / "compact-5.png") as im:
            item = _expression.prepare_inline(im)
        with patch.object(reader.script, "read", return_value=[script]), \
                patch.object(reader.expression, "read", return_value=[None]), \
                patch.object(reader.verifier, "recover", return_value=None), \
                patch.object(reader.verifier, "check", return_value=None):
            answer, = reader.read([item])
        self.assertEqual([x["text"] for x in answer["readings"]], ["(A_{1},s_{1})", "A_{2}"])

    def test_strong_print_can_correct_uncertain_runs_but_preserves_resolved_structure(self):
        for old, new, confidence, expected in [
                (r"4_{\beta}^{2}", r"4\beta^{2}", .47, True),
                ("3x^{2}", "3x^{2}z", .61, True),
                ("3x^{2}", "3x^{2}z", .98, False),
                ("s^{ab},", r"s^{\alpha},", .64, False),
                ("y_{j}", "y_{3}", .76, False),
                ("A=T_{j}", "A=T_{3}", .76, False),
                ("A_{2}=T_{j}", "A_{2}=T_{3}", .76, False),
                ("a+px", "a+p^{x}", .53, False),
                (r"Q_{\alpha\beta}(y)", r"Q_{\alpha}\beta(y)", .58, False),
                ("x^{c},", "x^{c}", .71, False),
                (r"f\star X.", r"f\ast X", .89, False),
                ("b+uv", "b+u!v", .85, False),
                ("(^{B}_{2z}", r"(B_{\nu})_{\rho}", .54, True)]:
            with self.subTest(old=old, new=new):
                self.assertEqual(_print_choice.accept(old, new, .99, gated=True, original_confidence=confidence),
                                 expected)

    def test_weak_script_may_contain_a_stop_a_prime_or_an_oblique_fraction(self):
        for old, new, score in [(r"\theta_{.}", r"\theta.", .92),
                                ("y^{la}", "y'^{a}", .88), ("2_{x}^{c}", "2/x.", .95),
                                ("B_{q}", "B_{g}", .97)]:
            with self.subTest(old=old):
                self.assertTrue(_print_choice.accept(old, new, score, gated=True, original_confidence=.6))
                self.assertFalse(_print_choice.accept(old, new, score, gated=True, original_confidence=.97))
        self.assertFalse(_print_choice.accept("2_{y}^{c}", "2/x.", .95, gated=True, original_confidence=.6))
        self.assertFalse(_print_choice.accept("y^{ka}", "y'^{a}", .88, gated=True, original_confidence=.6))

    def test_detached_comma_needs_a_complete_alternate_reading(self):
        merged = r"G=A_{\omega}"
        split = "G=A_{o},"
        for hint, votes, expected in [("G=A_{o}", [80, 110], split), ("G=A_{o}", [80], merged),
                                      ("G=A_{b}", [80, 110], merged), ("", [80, 110], merged)]:
            choices = [(merged, [.98]*4, [60, 110, 125]), (split, [.94]*5, votes)]
            with patch.object(self.reader, "candidates", return_value=choices):
                self.assertEqual(self.reader._vote(None, None, hint=hint)[0], expected)
        self.assertTrue(_print_choice.accept("G=A_{o}", split, .92, gated=True))
        self.assertFalse(_print_choice.accept("G=A_{o}", split, .83, gated=True))

    def test_numbered_series_needs_the_same_letter_as_a_strong_alternative_twice(self):
        levels = ["", "_", "", "_", "", "", "", "", "_"]
        boxes = [(12*i, 1, 12*i+10, 14) for i in range(len(levels))]
        for confidence, matched, expected in [(.29, set(), "c1c2...ct"), (.09, set(), "e1e2...ct"),
                                               (.29, {2}, "e1e2...ct")]:
            labels = list("e1e2...ct")
            strengths = [.72, 1., .71, 1., 1., 1., 1., .99, 1.]
            data = {}
            for i, support in ((0, .28), (2, confidence)):
                row = np.zeros(len(_print.LABELS))
                row[_print.LABELS.index("c")] = support
                data[boxes[i]] = row, None
            _print._serial_indices(labels, strengths, levels, boxes, data, matched)
            self.assertEqual("".join(labels), expected)

    def test_tall_semicolon_has_to_extend_below_the_letter(self):
        for top, expected in [(2, None), (6, "a;")]:
            boxes = [(1, 2, 22, 24), (28, top, 34, top+23)]
            self.assertEqual(_notation.compose(["a", ";"], ["", ""], boxes, 2, top+21), expected)

    def test_faint_stop_after_a_matched_delimiter_stays_above_its_tip(self):
        for bottom, expected in [(25, "."), (31, ",")]:
            boxes = [(0, 0, 9, 31), (11, 6, 27, 24), (29, 0, 38, 31), (41, 19, 45, bottom)]
            data = {}
            for c, box in zip("(a),", boxes, strict=True):
                row = np.zeros(len(_print.LABELS))
                row[_print.LABELS.index(c)] = 1.
                data[box] = row, None
            row[_print.LABELS.index(".")] = .25
            row[_print.LABELS.index(",")] = .75
            self.assertEqual(_print._read_glyphs(boxes, data)[0][-1], expected)

    def test_repeated_index_needs_an_independent_cut_with_the_dot(self):
        middle = (68, 15, 76, 34)
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("i")] = .995
        for letter, level, top, offset, expected in [(r"\iota", "_", 21, 0, True), ("i", "", 4, 0, True),
                                                    (r"\iota", "_", 21, 4, False),
                                                    (r"\iota", "^", 21, 0, False)]:
            labels, levels = ["x", "i", "y", letter], ["", "_", "", level]
            boxes = [(2, 5, 23, 29), (24, 15+offset, 33, 35), (42, 6, 66, 31), (68, top, 77, 34)]
            _print._dotted_index(labels, [1.]*4, levels, boxes, {middle: (row, None)}, set())
            self.assertEqual((labels[3], levels[3], boxes[3]) == ("i", "_", middle), expected)

    def test_missing_comma_in_a_repeated_argument(self):
        def verify(a, b):
            return _print_choice.accept(a, b, .94, gated=True, original_confidence=.89)
        self.assertTrue(verify("(xX)", "(x,x)"))
        self.assertFalse(verify("(xy)", "(x,x)"))
        self.assertFalse(verify("xx", "(x,x)"))

    def test_pair_confirmation_keeps_the_script_role_and_the_visible_stop(self):
        self.assertTrue(_print_choice.accept("z_{v}", "z_{i},", .99, gated=True, alternatives=["z_{i}"]))
        self.assertFalse(_print_choice.accept("z_{v}", "z^{i},", .99, gated=True, alternatives=["z^{i}"]))
        self.assertTrue(_print_choice.accept("z_{i}", "z_{i},", .88, gated=True))
        self.assertFalse(_print_choice.accept("z_{i}", "z_{i},", .88, gated=False))

    def test_alternatives_can_corroborate_a_weak_base_only(self):
        for text, choices, expected in [("b_{1}", ("b_{1}",), True), ("b_{1}", ("a_{1}",), False),
                                        ("b^{1}", ("b^{1}",), False), ("b_{2}", ("b_{2}",), False)]:
            self.assertEqual(_print_choice.accept(r"\lambda_{1}", text, .999, gated=True, alternatives=choices),
                             expected)
        self.assertFalse(_print_choice.accept(r"\lambda_{1}", "b_{1}", .999, gated=False,
                                       alternatives=("b_{1}",)))

    def test_low_gate_needs_two_independent_passes(self):
        reader = Reader()._reader
        with Image.open(DATA / "compact-5.png") as im:
            item = _expression.prepare_inline(im)
        for scores, accepted in [([.99, .7], False), ([.91, .94], True)]:
            result = {"math": .6, "readings": []}
            with patch.object(reader.script, "read", return_value=[{"math": v} for v in scores]):
                reader._retry_print(item, result)
            self.assertEqual(bool(result["readings"]), accepted)
            self.assertEqual(result["math"], min(scores) if accepted else .6)

    def test_book_greek_index_needs_confirmation_and_two_passing_math_scores(self):
        reader = Reader()._reader
        image = Image.new("L", (44, 32), 255)
        image.paste(0, (3, 3, 22, 24))
        image.paste(0, (24, 15, 41, 30))
        item = _expression.prepare_inline(image)
        for label, gate, confirm, second, accepted in [
                (r"\beta_{n}", .38, .95, .98, True), ("B_{n}", .38, .95, .98, False),
                (r"\beta_{n}", .24, .95, .98, False), (r"\beta_{n}", .38, .90, .98, False),
                (r"\beta_{n}", .38, .95, .65, False)]:
            result = {"math": gate, "readings": []}
            book = Mock()
            book.recognize.return_value = (label, .95)
            with patch.object(reader.verifier, "printed", return_value=None), \
                    patch.object(reader.verifier, "_confirm", return_value=confirm), \
                    patch.object(reader.script, "read", return_value=[{"math": .99}, {"math": second}]):
                reader._retry_print(item, result, book)
            self.assertEqual(bool(result["readings"]), accepted)
            self.assertEqual(result["math"], second if accepted else gate)

    def test_book_differential_needs_a_close_match_and_two_passing_math_scores(self):
        reader = Reader()._reader
        image = Image.new("L", (48, 37), 255)
        image.paste(0, (3, 5, 23, 33))
        image.paste(0, (26, 13, 45, 33))
        item = _expression.prepare_inline(image)
        for text, strength, second, accepted in [(r"\partial x", .99, .90, True), ("dy", .99, .89, False),
                                                  ("dx", .91, .99, False), ("ds", .98, .93, True),
                                                  ("is", 1., .99, False), ("y", 1., .99, False)]:
            result = {"math": .72, "readings": []}
            book = Mock()
            book.recognize.return_value = (text, strength)
            scores = [{"math": v} for v in (.11, .99, second, .41)]
            with patch.object(reader.script, "read", return_value=scores):
                reader._retry_differential(item, result, book)
            self.assertEqual(result["math"], second if accepted else .72)
            self.assertEqual(result["readings"], [{"text": text, "confidence": strength}] if accepted else [])

    def test_equal_bars_remain_one_relation_beside_touching_glyphs(self):
        bars = np.zeros((10, 23), bool)
        bars[:4, 1:] = bars[-4:, :-1] = True
        self.assertFalse(_print_segments._separate(bars))
        self.assertFalse(_print_segments._separate(bars[:, ::-1]))

    def test_overlapping_upper_and_lower_indices_keep_distinct_roles(self):
        mask = np.zeros((25, 12), bool)
        mask[:12, :8] = mask[14:, 1:] = True
        self.assertEqual(_print_segments._separate(mask), [[1, 14, 12, 25], [0, 0, 8, 12]])
        labels = [r"\Sigma", r"\pm", "2"]
        boxes = [(1, 5, 14, 21), (15, 15, 26, 26), (14, 1, 22, 13)]
        levels = _notation.roles(labels, boxes, 1, 25)
        self.assertEqual(levels, ["", "_", "^"])
        self.assertEqual(_notation.compose(labels, levels, boxes, 1, 25), r"\Sigma_{\pm}^{2}")

    def test_high_digit_can_be_taller_than_the_lowercase_base(self):
        boxes = [(0, 10, 12, 20), (11, 0, 18, 12)]
        self.assertEqual(_notation.roles(["x", "3"], boxes, 0, 20), ["", "^"])
        # A detached mark directly over the letter is not an exponent.
        self.assertEqual(_notation.roles(["w", "J"], [(0, 15, 13, 29), (2, 0, 10, 8)], 0, 29),
                         ["", ""])

    def test_marks_near_a_lower_index_do_not_move_plus_to_the_baseline(self):
        boxes = [(0, 0, 28, 31), (30, 26, 45, 50), (46, 28, 69, 51), (73, 26, 86, 51)]
        labels = list("Fk+1")
        self.assertEqual(_notation.roles(labels, boxes, 0, 55), ["", "_", "_", "_"])
        boxes[2:] = [(46, 7, 69, 30), (73, 0, 86, 31)]
        self.assertEqual(_notation.roles(labels, boxes, 0, 50), ["", "_", "", ""])

    def test_ellipsis_tracks_commas_despite_a_deep_subscript(self):
        labels = list("p,...,pq")
        boxes = [(i*20, 10, i*20+15, 34) for i in range(len(labels))]
        boxes[1] = (21, 28, 27, 40)
        boxes[5] = (101, 28, 107, 40)
        for i in (2, 3, 4):
            boxes[i] = (20*i, 28, 20*i+5, 34)
        boxes[-1] = (141, 33, 155, 60)
        levels = [""]*7 + ["_"]
        self.assertEqual(_notation.compose(labels, levels, boxes, 0, 60), r"p,\ldots,p_{q}")

    def test_an_ambiguous_stem_needs_evidence_for_a_numbered_list(self):
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("1")] = .08
        boxes = list(range(8))
        for text, expected in [("plp2...p", "1"), ("plp3...p", "l"), ("plq2...p", "l")]:
            labels = list(text)
            _print._serial_indices(labels, [1., .9] + [1.]*6, ["", "_", "", "_"]+[""]*4,
                                   boxes, {1: (row, None)}, set())
            self.assertEqual(labels[1], expected)

    def test_ambiguous_upright_strokes_require_numeric_context(self):
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("1")] = .31
        row[_print.LABELS.index("l")] = .68
        for text, expected, matched in [("x=l", "x=1", set()), ("(l-x)", "(1-x)", set()),
                                         ("y=ln", "y=ln", set()), ("x=l", "x=l", {2}),
                                         ("l=x", "l=x", set()), ("x=I", "x=I", set())]:
            labels = list(text)
            boxes = list(range(len(labels)))
            _print._unit_operand(labels, [.68]*len(labels), [""]*len(labels), boxes,
                                 {i: (row, None) for i in boxes}, matched)
            self.assertEqual("".join(labels), expected)

    def test_book_digit_requires_a_numeric_operand_or_another_digit(self):
        row = np.zeros(len(_print.LABELS))
        row[_print.LABELS.index("1")] = .08
        row[_print.LABELS.index("l")] = .92
        for text, expected, score in (("(l+x)", "(1+x)", .96), ("y=l5x", "y=15x", .72),
                                      ("y=l", "y=l", .72), ("y=ln(x)", "y=ln(x)", .99),
                                      ("y=lim", "y=lim", .99), ("l=x", "l=x", .99)):
            labels = list(text)
            boxes = list(range(len(labels)))
            _print._unit_operand(labels, [.92]*len(labels), [""]*len(labels), boxes,
                                 {i: (row, None) for i in boxes}, set(),
                                 {text.index("l"): (score, .94)})
            self.assertEqual("".join(labels), expected)

    def test_min_and_max_are_allowed_as_complete_subscripts(self):
        boxes = [(2, 10, 20, 36), (22, 20, 43, 36), (48, 15, 53, 36), (57, 21, 72, 37),
                 (80, 14, 109, 24), (118, 2, 134, 28)]
        for name in ("min", "max", "mix"):
            labels = list("y"+name+"=2")
            levels = _notation.roles(labels, boxes, 2, 35)
            expected = None if name == "mix" else "y_{\\" + name + "}=2"
            self.assertEqual(_notation.compose(labels, levels, boxes, 2, 35), expected)

    def test_function_names_require_an_argument_or_script(self):
        from fastimr import _book
        for text in [r"\min_{y}F(x,y)", r"\sin(x)", r"\mathrm{Ext}(A,B)", r"\mathrm{Hom}(A,B)"]:
            labels, levels = _book._tokens(text)
            boxes = [(20*i, 0, 20*i+15, 30) for i in range(len(labels))]
            self.assertEqual(_notation.compose(labels, levels, boxes, 0, 30), text)
        self.assertIsNone(_notation._function(list("minimum"), [""]*7, 0))
        self.assertIsNone(_notation._function(list("plain(x)"), [""]*8, 0))

    def test_keep_existing_pairing_primes_and_consistent_indices(self):
        for old, new in [("O(p,q).", r"(\chi p,q)."), ("(s<a),", r"G<a\lambda"),
                         ("I=I',I=I''", "I=p,I=p"), ("G'", "G^{f}"),
                         ("F_{0},F_{1}", "E_{0},F_{1}"),
                         (r"\partial_{i}F=F_{i}", r"\partial_{i}F=F_{j}"),
                         ("f_{n}(x)", "f,(x)")]:
            self.assertFalse(_print_choice.accept(old, new, .999, gated=True), old)
        self.assertFalse(_print_choice.accept("", r"\cdots j", .99, gated=False))

    def test_large_profile_embeddings_preserve_batch_order(self):
        items = [np.full((12, 8), 128, np.uint8), np.eye(15, dtype=np.uint8)*255]
        expected = self.reader.model.predict(items)
        actual = self.reader.model.predict(items*65)
        for ref, batch in zip(expected, actual, strict=True):
            np.testing.assert_allclose(batch, np.tile(ref, (65, 1)), atol=1e-5)

    def test_sloping_inequality_needs_a_third_stroke(self):
        ink = np.zeros((16, 16), np.uint8)
        x = np.arange(16)
        ink[x//3, x] = 255
        ink[10-x//3, x] = 255
        box = (0, 0, 16, 16)
        self.assertFalse(_print_segments._underlined(ink, box))
        ink[15-x//3, x] = 78
        self.assertFalse(_print_segments._underlined(ink, box))
        ink[15-x//3, x] = 255
        self.assertTrue(_print_segments._underlined(ink, box))

    def test_raised_comma_and_index_on_a_closing_delimiter(self):
        for text, boxes, expected in [
            ("Mp,q", [(0, 10, 23, 34), (24, 0, 34, 15), (35, 10, 38, 17), (39, 0, 49, 15)], "M^{p,q}"),
            ("(n)2", [(0, 0, 10, 34), (11, 10, 24, 29), (25, 0, 35, 34), (36, 18, 45, 34)], "(n)_{2}"),
        ]:
            levels = _notation.roles(list(text), boxes, 0, 34)
            self.assertEqual(_notation.compose(list(text), levels, boxes, 0, 34), expected)

    def test_membership_and_round_epsilon_are_distinct(self):
        boxes = [(0, 0, 15, 25), (16, 9, 28, 23), (30, 0, 44, 25)]
        data = {}
        for label, box in zip(["2", r"\in", "3"], boxes, strict=True):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(label)] = 1.
            data[box] = row, None
        self.assertEqual(_print._read_glyphs(boxes, data)[0], ["2", r"\in", "3"])
        self.assertEqual(_print._read_glyphs(boxes[:2], data)[0], ["2", r"\epsilon"])
        raised = boxes[:2] + [(30, 16, 38, 31)]
        data[raised[-1]] = data[boxes[-1]]
        self.assertEqual(_print._read_glyphs(raised, data)[0], ["2", r"\epsilon", "3"])

    def test_keep_specialized_operators_supported_by_the_sequence_reader(self):
        for original in (r"A\rtimes B", r"A\stackrel{f}{\to} B",
                         r"A\wedge_{R} B", r"A\longrightarrow B"):
            for options in (dict(gated=True), dict(gated=False, sequence=True)):
                self.assertFalse(_print_choice.accept(original, r"A\to B", .998, **options))
        self.assertTrue(_print_choice.accept(r"A\rtimes B", r"A\to B", .998, gated=False))

    def test_descenders_in_products_and_in_actual_scripts(self):
        for text, boxes, expected in [
            ("yF", [(0, 9, 14, 33), (17, 0, 34, 26)], ""),
            ("yF", [(0, 9, 14, 33), (17, 0, 29, 17)], "^"),
            ("y6", [(0, 9, 14, 35), (17, 0, 30, 28)], ""),
            ("p1", [(0, 9, 14, 35), (17, 0, 25, 28)], ""),
            ("y2", [(0, 9, 14, 35), (17, 0, 28, 17)], "^"),
            ("tg", [(0, 2, 14, 22), (17, 8, 34, 28)], ""),
            ("Dj", [(0, 0, 19, 24), (20, 13, 30, 32)], "_"),
        ]:
            height = max(b[3] for b in boxes)
            self.assertEqual(_notation.roles(list(text), boxes, 0, height), ["", expected])

    def test_product_needs_math_on_the_same_line(self):
        for text, expected in [("C(p)=yF", "C(p)=yF"), ("yF", None), ("it=x", None),
                               ("new=f(x)", None), ("M+ia+jb", "M+ia+jb"), ("M+it", None)]:
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(text))]
            self.assertEqual(_notation.compose(list(text), [""]*len(text), boxes, 0, 30), expected)

    def test_products_of_functions_have_separate_spaced_arguments(self):
        labels = list("2sinxcosx.")
        boxes = [(2, 4, 19, 30), (30, 10, 44, 29), (46, 2, 53, 29), (56, 8, 75, 29),
                 (87, 11, 106, 30), (116, 10, 131, 29), (132, 10, 149, 29), (151, 10, 165, 30),
                 (176, 11, 196, 30), (198, 23, 204, 29)]
        self.assertEqual(_notation.compose(labels, [""]*10, boxes, 2, 28), r"2\sin x\cos x.")
        tight = [(i*20, 2, i*20+18, 30) for i in range(len(labels))]
        self.assertIsNone(_notation.compose(labels, [""]*10, tight, 2, 28))

    def test_lowered_indices_beside_greek_and_descending_letters(self):
        for labels, boxes, expected in [
                ([r"\alpha", "i", "1", ","],
                 [(2, 2, 17, 17), (20, 7, 29, 26), (31, 8, 42, 28), (45, 13, 50, 21)], ["", "_", "_", ""]),
                ([r"\varphi", "p"], [(2, 10, 20, 35), (21, 20, 40, 41)], ["", "_"]),
                ([r"\varphi", "p"], [(2, 10, 20, 35), (21, 12, 40, 36)], ["", ""]),
                (list("Sijk"), [(2, 2, 23, 29), (28, 16, 36, 35), (37, 18, 51, 43),
                                (54, 15, 69, 35)], ["", "_", "_", "_"])]:
            roles = _notation.roles(labels, boxes, 2, 41)
            self.assertEqual(roles, expected)
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 41), "S_{ijk}")

    def test_script_comma_keeps_separate_the_next_base_in_a_list(self):
        labels = [r"\alpha", "1", "2", ",", "1"]
        boxes = [(2, 2, 17, 17), (22, 9, 31, 27), (33, 9, 45, 26), (46, 19, 52, 28), (60, 9, 68, 27)]
        roles = _notation.roles(labels, boxes, 2, 26)
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 26), r"\alpha_{12,1}")
        boxes[-1] = (60, 2, 74, 18)
        roles = _notation.roles(labels, boxes, 2, 26)
        self.assertEqual(_notation.compose(labels, roles, boxes, 2, 26), r"\alpha_{12},1")

    def test_cross_term_needs_two_independently_powered_variables(self):
        for middle, expected in [("buv", "au^{2}+buv+cv^{2}"), ("but", None), ("and", None),
                                 ("buu", None), ("abuv", None)]:
            text = "au2+" + middle + "+cv2"
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(text))]
            levels = ["^" if c.isdigit() else "" for c in text]
            self.assertEqual(_notation.compose(list(text), levels, boxes, 0, 30), expected)

    def test_numeric_product_requires_repeated_factors_in_another_term(self):
        for middle, expected in [("ATu", "3ATu+A^{2}u"), ("BTu", None), ("ATv", None)]:
            labels = list("3" + middle + "+A2u")
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(labels))]
            levels = ["^" if c == "2" else "" for c in labels]
            self.assertEqual(_notation.compose(labels, levels, boxes, 0, 30), expected)
        self.assertEqual(_notation.compose(["m", "D", r"\rho"], ["", "", "_"], boxes[:3], 0, 30),
                         r"mD_{\rho}")

    def test_small_round_epsilon_followed_by_a_period(self):
        boxes = [(0, 0, 18, 30), (21, 6, 43, 28), (47, 10, 58, 24), (60, 19, 65, 24)]
        data = {}
        for label, box in zip(["b", "+", r"\in", "."], boxes, strict=True):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(label)] = 1.
            data[box] = row, None
        self.assertEqual(_print._read_glyphs(boxes, data)[0], ["b", "+", r"\epsilon", "."])

    def test_touching_subscript_and_comma_need_a_vertical_shift(self):
        def confident(label):
            row = np.zeros(len(_print.LABELS))
            row[_print.LABELS.index(label)] = 1
            return row, None

        ink = np.zeros((30, 55), np.uint8)
        base = (0, 0, 23, 24)
        tail = (24, 14, 44, 30)
        lower = (24, 20, 36, 30)
        for corner, allowed in [((36, 14, 42, 23), True), ((36, 20, 42, 29), False)]:
            views = {(base, tail): {60, 80}}
            data = {base: confident("A"), tail: confident("P"),
                    lower: confident("r"), corner: confident(",")}
            with patch.object(_print, "_cuts", return_value=[(lower, corner)]):
                _print._unjoin(None, ink, views, data)
            self.assertEqual((base, lower, corner) in views, allowed)

    def test_accent_can_use_a_clearer_letter_only_at_the_same_print_size(self):
        def row(label, score=1.):
            values = np.zeros(len(_print.LABELS))
            values[_print.LABELS.index(label)] = score
            values[_print.LABELS.index("x")] += 1-score
            return values, None

        ink = np.zeros((24, 60), np.uint8)
        full, mark, stem = (0, 1, 16, 23), (6, 1, 9, 4), (0, 10, 16, 23)
        ink[1:4, 6:9] = 255
        ink[10:23, :16] = 255
        for other, expected in [((32, 10, 48, 23), r"\dot{x}"), ((32, 1, 48, 23), r"\dot{X}")]:
            data = {full: row("B"), mark: row("."), stem: row("X", .71), other: row("x")}
            marks = _print._stacked(None, ink, [(full, other)], data)
            self.assertEqual(marks[full][0], expected)

    def test_stable_script_beats_a_tied_split_prime(self):
        image = Image.new("L", (48, 23), 255)
        options = [("Q^{n}", [.9995], set(range(11))), ("Q'^{l}", [1.], set(range(7)))]
        with patch.object(self.reader, "candidates", return_value=options):
            self.assertEqual(self.reader.read(image)[0], "Q^{n}")
            self.assertIsNone(self.reader.read(image, book=object()))

    def test_weak_extra_votes_do_not_break_a_tie(self):
        image = Image.new("L", (48, 23), 255)
        options = [("a=q,", [.999], set(range(7))), (r"a=\Phi", [.9988], set(range(5))),
                   (r"a=\Phi", [.80], set(range(5, 15)))]
        with patch.object(self.reader, "candidates", return_value=options):
            self.assertEqual(self.reader.read(image)[0], "a=q,")
