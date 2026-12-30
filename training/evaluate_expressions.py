"""Measure compact scripts and the new inline routing on the same held-out inputs."""
import argparse
import json
from pathlib import Path
from time import monotonic

from fastimr import Reader


def evaluate(folder, mode):
    labels = json.loads((folder / "labels.json").read_text())
    reader = Reader(mode)
    started = monotonic()
    answers = reader.recognize_many(folder / name for name in labels)
    exact = sum(answer is not None and answer.latex.split() == text.split()
                for text, answer in zip(labels.values(), answers, strict=True))
    rejected = answers.count(None)
    print(mode, "exact", exact, "wrong", len(answers)-exact-rejected, "rejected", rejected,
          "seconds", round(monotonic()-started, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    for split in ("test", "alt-test"):
        folder = args.data / split
        if split == "alt-test" and not folder.is_dir():
            continue
        print(split, flush=True)
        for mode in ("expression", "script", "inline"):
            evaluate(folder, mode)
