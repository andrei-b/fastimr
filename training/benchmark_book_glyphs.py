"""Measure a book-specific linear correction on the frozen glyph classifier."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps

from fastimr import _engine


def feature_session(path):
    # Expose the input and output of the final linear layer in memory only.
    model = onnx.load(path)
    linear, softmax = model.graph.node[-2:]
    if (linear.op_type != "Gemm" or softmax.op_type != "Softmax" or
            softmax.input[0] != linear.output[0]):
        raise ValueError("Expected the detail classifier with a final Gemm and Softmax")
    outputs = [linear.input[0], linear.output[0]]
    for name in outputs:
        model.graph.output.append(onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, ["batch", None]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    _engine.validate_detail(session)
    return session, outputs


def glyph(path, scale):
    with Image.open(path) as source:
        image = source.convert("L")
    if scale > 1:
        image = ImageOps.expand(image, scale, fill=255)
        size = tuple(round(n / scale) for n in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    ink = ImageOps.invert(ImageOps.autocontrast(image))
    box = ink.point(lambda v: 255 if v > 75 else 0).getbbox()
    if box:
        return _engine.fit_glyph(np.asarray(ink.crop(box)))


def articles(root):
    books = defaultdict(list)
    for row in json.loads((root / "pieces.json").read_text()):
        if row["split"] not in ("dev", "test") or not re.fullmatch(r"[a-zA-Z0-9]", row["text"]):
            continue
        book, page, ids = row["source"].split("/")
        books[book].append((int(page), int(ids.split("-")[0]), root / row["image"], row["text"]))
    return books


def examples(rows, scale):
    # Sort before deduplication so every reference precedes the evaluation pages.
    seen = set()
    pixels, labels, reviewed = [], [], []
    for page, _, path, label in sorted(rows, key=lambda row: row[:2]):
        ink = glyph(path, scale)
        if ink is None:
            continue
        if page <= 3:
            seen.add(ink.tobytes())
        elif ink.tobytes() in seen:
            continue
        pixels.append(ink)
        labels.append(_engine.DETAIL_LABELS.index(label))
        reviewed.append(page <= 3)
    if not any(reviewed) or all(reviewed):
        raise ValueError("Need labeled glyphs on pages 1–3 and later pages")
    return np.stack(pixels)[:, None], np.array(labels), np.array(reviewed)


def fit(features, logits, labels):
    """Learn a residual on the original logits with L2 regularization."""
    weights = np.zeros((features.shape[1], logits.shape[1]))
    targets = np.eye(logits.shape[1])[labels]
    for _ in range(120):
        scores = logits + features @ weights
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        gradient = features.T @ (probabilities - targets) + .15 * weights
        weights -= .15 * gradient
    return weights


def evaluate(session, outputs, rows, scale, budgets):
    pixels, labels, reviewed = examples(rows, scale)
    features, logits = session.run(outputs, {"ink": pixels})
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)
    train = np.flatnonzero(reviewed)
    test = ~reviewed
    correct = logits[test].argmax(axis=1) == labels[test]

    def score(ids):
        weights = fit(features[ids], logits[ids], labels[ids])
        after = (logits[test] + features[test] @ weights).argmax(axis=1) == labels[test]
        return dict(matches=int(after.sum()), fixes=int((after & ~correct).sum()),
                    regressions=int((correct & ~after).sum()))

    result = dict(scale=scale, reviewed=len(train), evaluated=len(correct),
                  baseline=int(correct.sum()), **score(train))
    if budgets:
        result["subsets"] = {}
        for n in (10, 25, 50, 100):
            if n <= len(train):
                trials = [score(np.random.default_rng(seed).choice(train, n, replace=False))
                          for seed in range(10)]
                result["subsets"][n] = {k: float(np.mean([trial[k] for trial in trials]))
                                         for k in trials[0]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--model", type=Path, default=Path("src/fastimr/models/inline-detail.onnx"))
    parser.add_argument("--books", nargs="+", default=["ASENS_1997_367_384", "BSMF_1970_165_192"])
    parser.add_argument("--budgets", action="store_true", help="Also test smaller review sets at full size")
    args = parser.parse_args()
    books = articles(args.pool)
    session, outputs = feature_session(args.model)
    for book in args.books:
        if book not in books:
            parser.error(f"No reserved glyphs for {book}")
        for scale in (1, 6):
            result = evaluate(session, outputs, books[book], scale, args.budgets and scale == 1)
            print(json.dumps(dict(book=book, **result)), flush=True)
