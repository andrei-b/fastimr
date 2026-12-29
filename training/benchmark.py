"""Measure exact normalized LaTeX matches, counting rejected lines as misses."""
import argparse
import json
from pathlib import Path
import time

from fastimr import Reader
from render import tex


def evaluate(reader, cases):
    start = time.perf_counter()
    results = reader.recognize_many(cases)
    elapsed = time.perf_counter() - start
    hits = 0
    for result, target in zip(results, cases.values(), strict=True):
        if result is not None and result.latex.replace(" ", "") == tex(target).replace(" ", ""):
            hits += 1
    print(f"{hits}/{len(cases)} exact, {results.count(None)} rejected, "
          f"{1000 * elapsed / len(cases):.2f} ms/crop")


def labels(folder):
    return json.loads((folder / "labels.json").read_text())


def benchmark(root, mode):
    seen = set()
    for split in ("train", "dev", "mixed", "validation"):
        seen.update(labels(root / split).values())
    reader = Reader(mode=mode)
    for name in ("test", "unseen"):
        folder = root / name
        cases = {folder / path: label for path, label in labels(folder).items() if label not in seen}
        print(name, mode, end=" ", flush=True)
        evaluate(reader, cases)
        seen.update(cases.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--mode", choices=["line", "inline"], default="line")
    args = parser.parse_args()
    benchmark(args.data, args.mode)
