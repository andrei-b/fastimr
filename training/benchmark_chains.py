"""Measure full line readings and token error on reserved scan composites."""
import argparse
import json
from pathlib import Path
import re

from fastimr import Reader
from render import tex


def tokens(latex):
    return re.findall(r"\\[A-Za-z]+|[_^]\{.\}|[^\s]", latex)


def distance(target, prediction):
    row = list(range(len(prediction)+1))
    for i, t in enumerate(target):
        nxt = [i+1]
        for j, p in enumerate(prediction):
            nxt.append(min(row[j]+(p != t), row[j+1]+1, nxt[-1]+1))
        row = nxt
    return row[-1]


def evaluate(reader, folder):
    labels = json.loads((folder / "labels.json").read_text())
    answers = reader.recognize_many(folder / name for name in labels)
    stats = []
    for (name, label), answer in zip(labels.items(), answers, strict=True):
        target = tex(label)
        pred = answer.latex if answer else ""
        errors = distance(tokens(target), tokens(pred))
        stats.append(dict(name=name, target=target, prediction=pred,
                          errors=errors, total=len(tokens(target))))
    errors = sum(r["errors"] for r in stats)
    total = sum(r["total"] for r in stats)
    print(folder.name, "exact", sum(not r["errors"] for r in stats), "/", len(stats),
          "rejected", answers.count(None), "token error", round(errors/total, 5), flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    reader = Reader("line")
    results = {str(f): evaluate(reader, f) for f in args.folders}
    if args.save:
        args.save.write_text(json.dumps(results, indent=2))
