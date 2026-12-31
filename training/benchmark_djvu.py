"""Measure exact inline recognition on held-out DjVu composites with optional heads."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from benchmark_book_glyphs import feature_session
from fastimr import Reader, _engine


class AdaptedDetail:
    """Replace only the detail session in a private benchmark reader."""

    def __init__(self, encoder, outputs, path):
        self.encoder = encoder
        self.outputs = outputs
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.head = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def run(self, names, feed):
        features, logits = self.encoder.run(self.outputs, feed)
        scores, = self.head.run(None, {"features": features, "logits": logits})
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        return [probs / probs.sum(axis=1, keepdims=True)]


def compare(folder, models, depths, model):
    original = Reader("inline")
    adapted = Reader("inline")
    encoder, outputs = feature_session(model)
    rows = [r for r in json.loads((folder / "pieces.json").read_text())
            if r["split"] == "test" and r["kind"] != "glyph"]
    for book in sorted({r["book"] for r in rows}):
        cases = [r for r in rows if r["book"] == book]
        files = [folder / row["image"] for row in cases]
        before = original.recognize_many(files)
        for depth in depths:
            detail = AdaptedDetail(encoder, outputs, models / f"{book}-paper_{depth}.onnx")
            adapted._reader.script.detail = detail
            adapted._reader.verifier._detail = detail
            after = adapted.recognize_many(files)
            counts = {kind: Counter() for kind in ("single", "double", "call")}
            for row, a, b in zip(cases, before, after, strict=True):
                ok = bool(a and a.latex == row["text"])
                correct = bool(b and b.latex == row["text"])
                counts[row["kind"]].update(total=1, baseline=int(ok), matches=int(correct),
                                           fixes=int(correct and not ok), regressions=int(ok and not correct))
            print(json.dumps(dict(book=book, depth=depth, results=counts)), flush=True)


def check_indices(pool, models, depths, model):
    """Measure transfer to real script images where two components separate."""
    encoder, outputs = feature_session(model)
    heads = {depth: AdaptedDetail(encoder, outputs, models / f"shared-indices-paper_{depth}.onnx")
             for depth in depths}
    rows = [r for r in json.loads((pool / "pieces.json").read_text())
            if r["split"] == "test" and re.fullmatch(r"[a-zA-Z][_^]\{[a-zA-Z0-9]\}", r["text"])]
    for scale in (1, 4, 6):
        pixels, truth = [], []
        for row in rows:
            with Image.open(pool / row["image"]) as source:
                image = source.convert("L")
            if scale > 1:
                image = ImageOps.expand(image, scale, fill=255)
                size = tuple(round(n / scale) for n in image.size)
                image = image.resize(size, Image.Resampling.LANCZOS)
            parts = _engine.separate_glyphs(_engine.prepare(image), 85)
            if len(parts) != 2 or not list(_engine.script_candidates(parts)):
                continue
            pixels.append(parts[1][1])
            truth.append(_engine.DETAIL_LABELS.index(row["text"][-2]))
        if not pixels:
            raise ValueError(f"No separable test indices at scale {scale}")
        inputs = {"ink": np.stack(pixels)[:, None]}
        before = encoder.run(["scores"], inputs)[0].argmax(1) == truth
        for depth, head in heads.items():
            after = head.run(None, inputs)[0].argmax(1) == truth
            print(json.dumps(dict(scale=scale, depth=depth, total=len(rows), evaluated=len(truth),
                                  baseline=int(before.sum()), matches=int(after.sum()),
                                  fixes=int((after & ~before).sum()), regressions=int((before & ~after).sum()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("djvu", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--depths", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument("--model", type=Path, default=Path(_engine.__file__).parent / "models/inline-detail.onnx")
    parser.add_argument("--index-pool", type=Path, help="Evaluate shared heads on GTDB indices instead")
    args = parser.parse_args()
    if args.index_pool:
        check_indices(args.index_pool, args.models, args.depths, args.model)
    else:
        compare(args.djvu, args.models, args.depths, args.model)
