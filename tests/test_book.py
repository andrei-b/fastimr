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

    def test_conflicting_labels_cannot_vote_for_themselves(self):
        ambiguous = BookReader(self.examples + [(print_crop("A", "1"), "K_{1}")])
        self.assertIsNone(ambiguous.recognize(print_crop("A", "2")))

    def test_reject_misalignment(self):
        for invalid in ("ABC", "A_{1}=A_{1}", "A^{1}"):
            with self.assertRaises(ValueError):
                BookReader([(print_crop("A", "1"), invalid)])
        with self.assertRaises(ValueError):
            BookReader([])
