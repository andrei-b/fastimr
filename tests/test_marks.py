import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

from fastimr import InlineVerifier, Reader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
try:
    from nemotron_inline import patterns
finally:
    sys.path.pop(0)


DATA = Path(__file__).with_name("data")


def sample(n):
    return DATA / f"marks-{n:02}.png"


class MarkTests(unittest.TestCase):
    def test_complete_marked_spans(self):
        cases = {
            1: "G'", 2: r"K^{\ast}", 3: "K^{8}", 4: "x^{i}",
            5: r"\hat{x}", 6: r"\bar{y}", 7: r"\tilde{A}",
            8: "A^{i}_{j}", 9: r"\delta^{a}_{b}=0", 11: "G^{1}",
            12: "S'.", 13: "x'=0", 14: "A^{2}_{1}", 15: "A^{3}_{2}",
            16: "x'_{i}", 17: "X''",
        }
        predictions = Reader().recognize_many(sample(n) for n in cases)
        for n, result in zip(cases, predictions, strict=True):
            with self.subTest(n=n):
                self.assertIsNotNone(result)
                self.assertEqual(result.latex, cases[n])
                self.assertTrue(0 <= result.confidence <= 1)

    def test_recovery_does_not_replace_protected_ink(self):
        verifier = InlineVerifier()
        for n in (3, 4, 11):
            with Image.open(sample(n)) as image:
                self.assertIsNone(verifier.recover(image))
        with Image.open(sample(1)) as image:
            for original in ("G^{-1}", r"\mathbb{G}", "G+H", "G_{k}", "G(x)", "G,"):
                self.assertIsNone(verifier.recover(image, original))
        self.assertIsNone(verifier.recover(Image.new("L", (40, 20), 255)))

    def test_use_only_isolated_script_patterns_from_transcriptions(self):
        item = {"conversations": [{"from": "human", "value": "A$_{k}$"},
                                  {"from": "gpt", "value": r"V$_{XY}$, V$_{XY}$, X$^{2}$ "
                                   r"word$_{1}$ $_{a}$ H$_{2}$O Z$_{a.b}$ R$_{abc}$"}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ocr_6.jsonl"
            path.write_text(json.dumps(item))
            self.assertEqual(patterns(path), [("V", "_", "XY"), ("X", "^", "2")])
