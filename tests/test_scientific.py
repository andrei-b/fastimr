import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from fastimr import Reader, _scientific as sci

DATA = Path(__file__).parent / "data"


class ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader("scientific")

    def test_equations(self):
        for i, expected in {
            1: r"A\wedge B\cong C",
            2: r"\alpha\ltimes X\longrightarrow Y",
            3: r"\mathcal{F}(A,B)\cong\mathcal{G}(X,Y)",
            4: r"U'\stackrel{\pi}{\longrightarrow}V''",
            5: r"A_{V,V'}\otimes B_{i,j}\rightarrow C_{n+1}",
            6: r"A\subseteq B\cup C",
            7: r"(\alpha\ltimes E)\wedge X\cong\alpha\ltimes(E\wedge X)",
        }.items():
            with self.subTest(case=i):
                result = self.reader.recognize(DATA / f"scientific-{i}.png")
                self.assertIsNotNone(result)
                self.assertEqual(result.latex, expected)

    def test_token_boundaries_and_confidence(self):
        arrow = r"\stackrel{\pi}{\longrightarrow}"
        tokens = ["U", "'", arrow, "V", "''"]
        logits = np.full((len(tokens),len(sci.SYMBOLS)), -20, dtype=np.float32)
        for i, token in enumerate(tokens):
            logits[i,sci.INDEX[token]] = 10
        self.assertEqual(sci.decode(logits)[0], "U'"+arrow+"V''")
        logits[2,sci.INDEX["="]] = 10
        self.assertIsNone(sci.decode(logits))
        self.assertEqual(len(set(sci.SYMBOLS)),len(sci.SYMBOLS))

    def test_cli_and_order(self):
        png = DATA / "scientific-1.png"
        blank = Image.new("L", (50,40),255)
        result = self.reader.recognize_many([png, blank] * 34)
        self.assertEqual(result[1::2], [None]*34)
        raw = subprocess.check_output([sys.executable, "-m", "fastimr", "--mode", "scientific", png])
        self.assertEqual(json.loads(raw)[0]["latex"], result[0].latex)

    def test_review_filter(self):
        sys.path.insert(0, str(DATA.parents[1] / "training"))
        try:
            from corrections import convert, tokenize
        finally:
            sys.path.pop(0)
        self.assertFalse(tokenize(r"A\wedgefake B"))
        self.assertFalse(tokenize(r"\frac{1}{2}"))
        self.assertEqual(tokenize(r"\(\alpha\cong B\)"), tokenize("α≅B"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = (DATA / "scientific-1.png").read_bytes()
            row = {"format":"fastimr-correction/1","text":r"A\wedge B\cong C",
                   "png_base64":base64.b64encode(data).decode("ascii")}
            (root / "teacher.json").write_text(json.dumps(row))
            (root / "review.json").write_text(json.dumps(dict(row, verified=True)))
            self.assertEqual(convert(root, root / "training"), {"unverified":1,"accepted":1})
            (root / "heldout.png").write_bytes(data)
            reserved = root / "reserved" / "manifest.json"
            reserved.parent.mkdir()
            reserved.write_text(json.dumps({"cases":[{"image":"../heldout.png"}]}))
            self.assertEqual(convert(root, root / "training", reserved)["accepted"],0)


if __name__ == "__main__":
    unittest.main()
