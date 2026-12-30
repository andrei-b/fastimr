"""Measure inline readings on reserved GTDB and IBEM images, including abstentions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from fastimr import Reader
from render import tex


def cases(pieces, layouts, ibem, split):
    groups = defaultdict(list)
    for row in json.loads((pieces / "pieces.json").read_text()):
        text = row["text"]
        if row["split"] != split or len(text) < 2:
            continue
        if "{" in text:
            group = "scripts"
        elif "(" in text:
            group = "calls"
        elif "+" in text or "-" in text:
            group = "binary"
        else:
            continue
        groups[group].append((pieces / row["image"], text))
    leaves = layouts / split / "leaves"
    for name, text in json.loads((leaves / "labels.json").read_text()).items():
        if len(text) > 1 and not text.endswith(("=", "-", "+")) and re.search(r"[+=(_^-]", text):
            groups["leaves"].append((leaves / name, tex(text)))
    if ibem:
        for row in json.loads(ibem.read_text()):
            if row["split"] == "dev":
                groups["IBEM-dev"].append((ibem.parent / row["image"], row["latex"]))
    return groups


def normalize(text):
    return re.sub(r"\s+", "", text.strip("$ "))


def evaluate(reader, groups):
    for group, rows in groups.items():
        answers = reader.recognize_many(p for p, _ in rows)
        correct = sum(bool(a) and normalize(a.latex) == normalize(t)
                      for a, (_, t) in zip(answers, rows, strict=True))
        print(group, "exact", correct, "wrong", len(rows)-correct-answers.count(None),
              "rejected", answers.count(None), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pieces", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("--ibem", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--composites", type=Path, help="Generate extra short equations in this folder")
    args = parser.parse_args()
    groups = cases(args.pieces, args.layouts, args.ibem, args.split)
    if args.composites:
        from scan_chains import generate

        generate(args.pieces, args.composites, args.split, 300, 1370, inline=True)
        labels = json.loads((args.composites / "labels.json").read_text())
        groups["composites"] = [(args.composites / name, text) for name, text in labels.items()]
    evaluate(Reader("inline"), groups)
