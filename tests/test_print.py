from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fastimr import Reader, _expression, _notation, _print, _print_segments


DATA = Path(__file__).with_name("data")


class PrintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = _print.PrintReader()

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

    def test_nested_index_and_adjacent_superscript(self):
        boxes = [(2, 3, 21, 31), (23, 25, 41, 37), (42, 33, 48, 42), (49, 3, 60, 19)]
        labels = ["h", "w", "1", "2"]
        roles = _notation.roles(labels, boxes, 3, 39)
        self.assertEqual(roles, ["", "_", "__", "^"])
        self.assertEqual(_notation.compose(labels, roles, boxes, 3, 39), "h_{w_{1}}^{2}")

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

    def test_second_pitch_only_for_uncertain_native_scan(self):
        image = Image.new("L", (84, 48), 255)
        with patch.object(self.reader, "_vote", side_effect=[None, ("X_{1}", .99)]) as vote:
            self.assertEqual(self.reader.read(image), ("X_{1}", .99))
            self.assertEqual(vote.call_args.args[0].size, (42, 24))
        with patch.object(self.reader, "_vote", return_value=("A_{1}", .97)) as vote:
            self.assertEqual(self.reader.read(image), ("A_{1}", .97))
            vote.assert_called_once()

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
            self.assertFalse(_print._accept(original, alternate, .999, gated=True))
        self.assertTrue(_print._accept("a_{2}", r"\alpha_{2}", .999, gated=True))
        self.assertTrue(_print._accept("A_{2}", "A_{2},", .99, gated=True))
        self.assertFalse(_print._accept("", "t_{o}", .99, gated=False))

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

    def test_alternatives_can_corroborate_a_weak_base_only(self):
        for text, choices, expected in [("b_{1}", ("b_{1}",), True), ("b_{1}", ("a_{1}",), False),
                                        ("b^{1}", ("b^{1}",), False), ("b_{2}", ("b_{2}",), False)]:
            self.assertEqual(_print._accept(r"\lambda_{1}", text, .999, gated=True, alternatives=choices),
                             expected)
        self.assertFalse(_print._accept(r"\lambda_{1}", "b_{1}", .999, gated=False,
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
            self.assertFalse(_print._accept(old, new, .999, gated=True), old)
        self.assertFalse(_print._accept("", r"\cdots j", .99, gated=False))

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
                self.assertFalse(_print._accept(original, r"A\to B", .998, **options))
        self.assertTrue(_print._accept(r"A\rtimes B", r"A\to B", .998, gated=False))

    def test_descenders_in_products_and_in_actual_scripts(self):
        for text, boxes, expected in [
            ("yF", [(0, 9, 14, 33), (17, 0, 34, 26)], ""),
            ("yF", [(0, 9, 14, 33), (17, 0, 29, 17)], "^"),
            ("tg", [(0, 2, 14, 22), (17, 8, 34, 28)], ""),
            ("Dj", [(0, 0, 19, 24), (20, 13, 30, 32)], "_"),
        ]:
            height = max(b[3] for b in boxes)
            self.assertEqual(_notation.roles(list(text), boxes, 0, height), ["", expected])

    def test_product_needs_math_on_the_same_line(self):
        for text, expected in [("C(p)=yF", "C(p)=yF"), ("yF", None), ("it=x", None),
                               ("new=f(x)", None)]:
            boxes = [(i*20, 0, i*20+15, 30) for i in range(len(text))]
            self.assertEqual(_notation.compose(list(text), [""]*len(text), boxes, 0, 30), expected)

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
