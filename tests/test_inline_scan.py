from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from fastimr import Reader, _expression as expr, _scan, _scientific as sci

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
try:
    from inline_data import tokenize
finally:
    sys.path.pop(0)


class InlineScanTests(unittest.TestCase):
    def test_vocabulary_and_complete_labels(self):
        symbols = _scan.SYMBOLS
        self.assertEqual(len(set(symbols)), len(symbols))
        self.assertEqual(symbols[:len(expr.SYMBOLS)], expr.SYMBOLS)
        for label, expected in [(r"$ r _ { p } ( z ) $", "r_{p}(z)"),
                                (r"\alpha^Q = X_d", r"\alpha^{Q}=X_{d}")]:
            self.assertEqual(sci.latex([symbols[i] for i in tokenize(label)]), expected)
        for label in (r"\frac{x}{y}", r"x+\alphab", "x_{123}", r"\int x"):
            self.assertEqual(tokenize(label), [])

    def test_five_views_must_agree_on_whole_argument(self):
        for text in ("r_{p}(z)", "SU(3)", "o(G^{2})"):
            strong = (text, .99, False)
            self.assertEqual(_scan.select([strong]*3), (text, .99))
            self.assertIsNone(_scan.select([strong]*2 + [("f(x)", .99, False)]*2
                                           + [(text, .79, False)]))
        for text in ("x_{p}", "word", "function(x)", "f(x", "a+", "=2"):
            self.assertIsNone(_scan.select([(text, .99, False)]*5))
        self.assertEqual(_scan.select([("x_{p}", .99, False)]*5, scripts=True), ("x_{p}", .99))

    def test_only_retry_missing_complete_views_in_order(self):
        reader = Reader("expression")._reader
        reader.scan = Mock()
        reader.scan.read.return_value = [None, ("SU(3)", .98)]
        short = [np.zeros((1, 32, 128))]*5
        wide = [np.zeros((1, 32, 704))]*5
        groups = [(None, x) for x in (short, short, [], wide, short[:4], short)]
        self.assertEqual(list(reader.retry_scans(groups, range(1, 6))), [(5, ("SU(3)", .98))])
        self.assertEqual(len(reader.scan.read.call_args.args[0]), 2)

    def test_inline_keeps_math_gate_and_existing_answer(self):
        reader = Reader("inline")._reader
        reader.expression.scan = Mock()
        reader.expression.scan.read.return_value = [("SU(3)", .98)]
        pixels = np.zeros((1, 32, 128))
        item = expr.InlineInput(pixels, (None, [pixels]*5), True, False)
        scripts = [{"math": .01, "readings": []},
                   {"math": .99, "readings": [{"text": "x_{2}", "confidence": .99}]},
                   {"math": .99, "readings": []}]
        with patch.object(reader.script, "read", return_value=scripts), \
                patch.object(reader.expression, "read", return_value=[None]*3):
            results = reader.read([item]*3)
        self.assertEqual([[r["text"] for r in x["readings"]] for x in results],
                         [[], ["x_{2}"], ["SU(3)"]])

    def test_packaged_scan_model(self):
        reader = Reader("expression")._reader
        views = [np.zeros((1, 32, 128), dtype=np.float32)]*5
        self.assertEqual(list(reader.retry_scans([(None, views)], [0])), [])
        self.assertIsInstance(reader.scan, _scan.ScanReader)
