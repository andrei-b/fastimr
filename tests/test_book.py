import unittest

from PIL import Image, ImageDraw, ImageFont

from fastimr import BookReader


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
        from fastimr import _book
        import numpy as np
        ink = np.full((32, 19), 245, dtype=np.uint8)
        adapted = _book._small(ink)
        self.assertEqual(adapted.shape, (13, 8))
        self.assertIsNone(_book._small(ink[:8]))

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
        self.assertEqual(core.recognize(image), before)
