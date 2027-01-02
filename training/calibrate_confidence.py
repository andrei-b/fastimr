"""Fit an inline review model from independently checked readings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fastimr.confidence import ConfidenceModel, _FEATURES


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(features, correct, groups, prior=None):
    """Regularized logistic regression, counting each original crop once."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if (len(groups) != len(y) or x.shape != (len(y), len(_FEATURES))
            or not np.isfinite(x).all() or set(y) != {0., 1.}):
        raise ValueError("Provide both correct and incorrect reviewed readings")
    counts = Counter(groups)
    weight = np.asarray([1. / counts[key] for key in groups])
    center = np.zeros(x.shape[1]) if prior is None else np.asarray(prior, dtype=np.float64)
    beta = center.copy()
    # A small local sample should only make a modest adjustment to
    # the existing model, even if the book is particularly easy.
    penalty = np.eye(x.shape[1]) * (2. if prior is None else 10.)
    penalty[0, 0] = 0. if prior is None else 2.
    for _ in range(60):
        p = sigmoid(x @ beta)
        gradient = x.T @ (weight * (y-p)) - penalty @ (beta-center)
        hessian = (x.T * (weight*p*(1-p))) @ x + penalty
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            return beta
    raise ValueError("Fit did not converge")


def load_rows(path, model):
    x, y, groups, pages = [], [], [], set()
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if type(row["correct"]) is not bool:
                raise ValueError("correct must be true or false after human review")
            page = row["page"]
            pages.add(page)
            groups.append((page, row["id"]))
            with Image.open(path.parent / row["image"]) as image:
                x.append(model.features(image, row["latex"], row["confidence"],
                                        verification=row.get("verification")))
            y.append(row["correct"])
    if not x:
        raise ValueError("Empty review file")
    return np.asarray(x), np.asarray(y), groups, pages


def save_model(weights, path):
    data = {"version": 1, "weights": dict(zip(_FEATURES, weights.tolist(), strict=True))}
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path, help="one checked reading per line in JSONL format")
    parser.add_argument("output", type=Path, help="new confidence JSON")
    parser.add_argument("--test", type=Path, help="separate pages for evaluation")
    parser.add_argument("--from-scratch", action="store_true", help="omit the bundled model prior")
    args = parser.parse_args()
    model = ConfidenceModel()
    x, y, groups, pages = load_rows(args.reviews, model)
    weights = fit(x, y, groups, None if args.from_scratch else model.weights)
    print(f"Fitted on {len(set(groups))} crops from {len(pages)} pages")
    if args.test:
        test, labels, _, held = load_rows(args.test, model)
        if held & pages:
            parser.error("Evaluation and calibration pages overlap")
        for name, beta in (("Bundled", model.weights), ("Fitted", weights)):
            scores = sigmoid(test @ beta)
            brier = np.mean((scores-labels)**2)
            print(f"{name} Brier score {brier:.5f} on {len(labels)} readings")
    save_model(weights, args.output)


if __name__ == "__main__":
    main()
