"""Fit pairwise logistic rankers to the frozen ONNX readers' predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fastimr import _line, _selector
from render import tex
import scan_chains
import scan_layouts


def examples(models, folders, fragment):
    base = _line.LineReader(models / ("fragments.onnx" if fragment else "wide.onnx"))
    adapted = _line.LineReader(models / "adapted.onnx") if fragment else None
    for folder in folders:
        labels = list(json.loads((folder / "labels.json").read_text()).items())
        for start in range(0, len(labels), 32):
            crops, targets = [], []
            for name, label in labels[start:start+32]:
                with Image.open(folder / name) as image:
                    crop = _line.Crop.make(image.copy()) if fragment else _line.prepare_equation(image)
                if crop is None or (not fragment and (crop.pixels.shape[-1] <= _line.SHORT_WIDTH
                                                      or _line.has_long_bar(crop.pixels))):
                    continue
                crops.append(crop)
                targets.append(tex(label).replace(" ", ""))
            groups = _selector.candidates(base, crops, adapted)
            yield from zip(groups, targets, strict=True)


def fit(samples, output):
    pairs = []
    total = available = primary = 0
    for group, target in samples:
        total += 1
        rows = _selector.features(group)
        correct = [v for text, _, v in rows if text.replace(" ", "") == target]
        wrong = [v for text, _, v in rows if text.replace(" ", "") != target]
        primary += int(bool(group[0]) and group[0][0].replace(" ", "") == target)
        available += bool(correct)
        for pos in correct:
            for neg in wrong:
                pairs.append(np.subtract(pos, neg, dtype=np.float64))
    print(output.name, total, "first", primary, "any", available, "pairs", len(pairs), flush=True)
    if not pairs:
        raise ValueError("No disagreements with a correct alternative")
    # Penalized logistic regression on correct minus incorrect view features.
    x = np.stack(pairs)
    scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-5)
    x /= scale
    weights = np.zeros(x.shape[1])
    penalty = np.eye(len(weights)) * (len(x) * .035)
    for _ in range(12):
        prob = 1/(1+np.exp(np.clip(x @ weights, -40, 40)))
        hessian = (x.T * (prob*(1-prob))) @ x + penalty
        weights += np.linalg.solve(hessian, x.T @ prob - penalty @ weights)
    output.write_text(json.dumps((weights / scale).tolist(), indent=2) + "\n")


def train(root, pieces, models, mode, generate):
    if mode == "wide":
        data = root / "rank-lines"
        if generate:
            scan_chains.generate(pieces, data, "train", 1200, 1822)
        folders = [data]
    else:
        data = root / "rank"
        if generate:
            buckets = scan_layouts.pool([pieces, root / "operators"], "train")
            scan_layouts.generate(buckets, data, 1050, 1821)
        folders = [data / "leaves"]
    fit(examples(models, folders, mode == "display"), models / f"{mode}-selector.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("pieces", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--mode", choices=["display", "wide"], required=True)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    train(args.layouts, args.pieces, args.models, args.mode, not args.reuse)
