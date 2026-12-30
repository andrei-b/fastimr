"""Score every complete display, including failed segmentation and rejected readings."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from fastimr import Reader


def evaluate(reader, folder):
    records = json.loads((folder / "layouts.json").read_text())
    start = time.monotonic()
    answers = reader.recognize_many(folder / name for name in records)
    metrics = defaultdict(lambda: [0, 0, 0])
    for record, answer in zip(records.values(), answers, strict=True):
        exact = answer is not None and answer.latex.replace(" ", "") == record["text"].replace(" ", "")
        for key in (record["family"], "all"):
            metrics[key][0] += int(exact)
            metrics[key][1] += int(answer is None)
            metrics[key][2] += 1
    print(folder.name, "exact, rejected, total", dict(metrics), round(time.monotonic()-start, 2), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    reader = Reader("display")
    for folder in args.folders:
        evaluate(reader, folder)
