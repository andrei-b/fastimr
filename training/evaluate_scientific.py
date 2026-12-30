"""Measure exact LaTeX, wrong results and rejections on disjoint crops."""
import argparse
import csv
from io import BytesIO, StringIO
import zipfile

from PIL import Image
from collections import Counter
import json
from pathlib import Path
import re

from fastimr import Reader


def normalized(text):
    return re.sub(r"\s+", "", text)


def evaluate(cases, readers):
    pending = dict(cases)
    tally = Counter()
    for reader in readers:
        results = reader.recognize_many(pending.keys())
        for path, result in zip(list(pending), results, strict=True):
            if result is None:
                continue
            expected = pending.pop(path)
            tally["correct" if normalized(expected) == normalized(result.latex) else "wrong"] += 1
    print(f'{len(cases)} crops, {tally["correct"]} exact, {tally["wrong"]} wrong, {len(pending)} rejected')


def real_formula(archive, readers):
    """Read the realFormula v1 archive directly, without extracting files."""
    with zipfile.ZipFile(archive) as z:
        prefix = "realFormula-public/"
        labels = csv.reader(StringIO(z.read(prefix + "test-corrected_normalized.csv").decode()))
        next(labels)
        rows = list(labels)
        count = Counter()
        for start in range(0, len(rows), 32):
            batch = rows[start:start+32]
            pending = list(range(len(batch)))
            images = []
            for _, name in batch:
                with Image.open(BytesIO(z.read(prefix + "img-corrected/" + name))) as img:
                    images.append(img.copy())
            for reader in readers:
                answers = reader.recognize_many(images[i] for i in pending)
                retry = []
                for i, answer in zip(pending, answers, strict=True):
                    if answer is None:
                        retry.append(i)
                        continue
                    count["correct" if normalized(batch[i][0]) == normalized(answer.latex) else "wrong"] += 1
                pending = retry
            count["rejected"] += len(pending)
        print("realFormula", len(rows), dict(count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--scans", type=Path, help="YAGF regression manifest, evaluation only")
    parser.add_argument("--real-formula", type=Path, help="realFormula.zip from Zenodo record 11296815")
    args = parser.parse_args()
    root = args.data / "test"
    cases = {root / k: v for k,v in json.loads((root / "labels.json").read_text()).items()}
    old = Reader("line")
    scientific = Reader("scientific")
    print("Line on scientific TeX", end=" ")
    evaluate(cases, [old])
    print("Scientific on scientific TeX", end=" ")
    evaluate(cases, [scientific])
    if args.real_formula:
        real_formula(args.real_formula, [Reader("multiline"), Reader("display"), scientific, old])
    if args.scans:
        scanned = {args.scans.parent / case["image"]: case["expected_latex"]
                   for case in json.loads(args.scans.read_text())["cases"]}
        for version, modes in [("0.4", [old]), ("0.5", [scientific, old])]:
            print(version, "on mixed book scans", end=" ")
            evaluate(scanned, [Reader("multiline"), Reader("display"), *modes])


if __name__ == "__main__":
    main()
