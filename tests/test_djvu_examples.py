import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import djvu_examples as dj


class DjvuExamplesTests(unittest.TestCase):
    def test_word_alignment_requires_a_span_for_each_letter(self):
        ink = Image.new("L", (60, 50))
        draw = ImageDraw.Draw(ink)
        draw.rectangle((10, 4, 17, 22), fill=255)
        draw.rectangle((21, 10, 29, 22), fill=255)
        text = '(word 10 27 30 46 "Ha")'
        result = list(dj.segments(ink, text))
        self.assertEqual([(c, box) for c, _, box in result],
                         [("H", [10, 4, 8, 19]), ("a", [21, 10, 9, 13])])
        draw.line((16, 15, 23, 15), fill=255)
        self.assertEqual(list(dj.segments(ink, text)), [])

    def test_paper_and_control_share_the_same_ink(self):
        paper = Image.fromarray(np.tile(np.arange(170, 210, dtype=np.uint8), (40, 1)))
        ink = Image.new("L", (25, 25))
        ImageDraw.Draw(ink).rectangle((9, 4, 15, 20), fill=255)
        sample, flat = dj.composite(ink, paper, random.Random(3), control=True)
        self.assertEqual(sample.getpixel((12, 12)), flat.getpixel((12, 12)))
        self.assertNotEqual(sample.getpixel((1, 1)), flat.getpixel((1, 1)))
        self.assertEqual(flat.getpixel((1, 1)), 255)

    def test_rejects_flat_or_dark_patches_and_overlapping_pages(self):
        for value in (255, 0, 187):
            self.assertEqual(list(dj.patches(Image.new("L", (220, 110), value), random.Random(4))), [])
        with self.assertRaisesRegex(ValueError, "separate pages"):
            dj.collect(SimpleNamespace(output=Path("."), train_pages=[3], test_pages=[3]))

    def test_labels_and_sources_stay_aligned_across_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sources = []
            for split in ("train", "test"):
                for i, c in enumerate("Ax12() "):
                    path = f"{split}-{i}.png"
                    paper = c == " "
                    size = (192, 96) if paper else (5, 15)
                    Image.new("L", size, 180 if paper else 255).save(root / path)
                    sources.append(dict(split=split, book="paper0" if paper else "ink0",
                                        image=path, text=c.strip()))
            (root / "sources.json").write_text(json.dumps(sources))
            dj.generate(root, 30, 42)
            rows = json.loads((root / "pieces.json").read_text())
            self.assertEqual(len(rows), 36)
            by_id = {r["image"]: r for r in sources}
            for r in rows:
                self.assertEqual(r["split"], by_id[r["paper"]]["split"])
                self.assertTrue(all(by_id[k]["split"] == r["split"] for k in r["ink"]))
                letters = "".join(by_id[k]["text"] for k in r["ink"])
                self.assertEqual(letters, r["text"].translate(str.maketrans("", "", "_^{}")))
                self.assertEqual(len(letters), len(r["boxes"]))
                with Image.open(root / r["image"]) as sample:
                    for x, y, w, h in r["boxes"]:
                        self.assertTrue(0 < x < x+w < sample.width and 0 < y < y+h < sample.height)
                self.assertTrue((root / "flat" / r["image"]).is_file())
