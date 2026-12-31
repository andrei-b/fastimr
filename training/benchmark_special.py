"""Evaluate complete composites and the ordered operator sequence, counting abstentions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from fastimr import Reader
from fastimr import _special
from fastimr._special import BINARY, RELATION, tex

SIGNS = {tex(c) for c in BINARY | RELATION}


def isolated(folder, split):
    """Measure classification with known boxes independently of segmentation."""
    reader = _special.SpecialReader(Path(_special.__file__).with_name("models"))
    records = [r for r in json.loads((folder / "pieces.json").read_text()) if r["split"] == split]
    correct = 0
    for start in range(0, len(records), 128):
        batch = records[start:start+128]
        crops = []
        for rec in batch:
            with Image.open(folder / rec["image"]) as image:
                crops.append(255 - np.asarray(image.convert("L")))
        answers = reader.operators(crops)
        correct += sum(c == r["text"] for r, (c, _) in zip(batch, answers, strict=True))
    print("isolated", split, correct, "/", len(records), flush=True)


def evaluate(folder, save=None):
    records = json.loads((folder / "layouts.json").read_text())
    rows = {}
    for family in ("chain", "fraction", "calculus"):
        mode = "line" if family == "chain" else "display"
        paths = [name for name, rec in records.items() if rec["family"] == family]
        results = Reader(mode).recognize_many(folder / name for name in paths)
        stats = Counter()
        for name, answer in zip(paths, results, strict=True):
            text = records[name]["text"]
            prediction = answer.latex if answer else ""
            operators = [tex(op["label"]) for op in records[name]["operators"] if tex(op["label"]) in SIGNS]
            predicted = [t for t in re.findall(r"\\[a-zA-Z]+", prediction) if t in SIGNS]
            stats["exact"] += tokens(text) == tokens(prediction)
            stats["signs"] += predicted == operators
            stats["rejected"] += answer is None
            stats["total"] += 1
            rows[name] = dict(target=text, prediction=prediction, family=family,
                              confidence=answer.confidence if answer else None)
        print(family, dict(stats), flush=True)
    if save:
        save.write_text(json.dumps(rows, indent=2))


def tokens(text):
    return re.findall(r"\\[A-Za-z]+|[^\s]", text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--signs", type=Path, help="directory with the isolated scan pieces")
    args = parser.parse_args()
    if args.signs:
        isolated(args.signs, args.folder.name)
    evaluate(args.folder, args.save)
