"""Measure and save optional book-specific classifiers with a frozen FastIMR encoder."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

import benchmark_book_glyphs as benchmark
from djvu_examples import composite
from fastimr import _engine


class Correction(nn.Module):
    """Add a learned correction to the original 68 class scores before softmax."""

    def __init__(self, features, classes, hidden):
        super().__init__()
        layers = []
        for width in hidden:
            layers.extend([nn.Linear(features, width), nn.ReLU()])
            features = width
        final = nn.Linear(features, classes, bias=False)
        nn.init.zeros_(final.weight)
        self.layers = nn.Sequential(*layers, final)

    def forward(self, features, logits):
        return logits + self.layers(nn.functional.normalize(features, dim=1))


def train(data, hidden, seed):
    features, logits, labels = map(torch.from_numpy, data)
    torch.manual_seed(seed)
    net = Correction(features.shape[1], logits.shape[1], hidden)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.025)
    # Anchor the adapter at the original scores. Use the same penalty,
    # examples and number of updates for each depth.
    for _ in range(90):
        scores = net(features, logits)
        loss = nn.functional.cross_entropy(scores, labels) + .002*(scores-logits).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def encode(session, outputs, pixels, labels):
    batches = [session.run(outputs, {"ink": np.stack(pixels[i:i+256])[:, None]})
               for i in range(0, len(pixels), 256)]
    features, logits = (np.concatenate(parts) for parts in zip(*batches))
    return features, logits, np.asarray(labels, dtype=np.int64)


def normalize(image):
    ink = ImageOps.invert(ImageOps.autocontrast(image))
    box = ink.point(lambda n: 255 if n > 75 else 0).getbbox()
    return _engine.fit_glyph(np.asarray(ink.crop(box))) if box else np.zeros((24, 24), np.float32)


def djvu_data(folder, sources, pieces, *, indices_only=False):
    # Real unscaled fragments provide a second check outside the composites.
    pixels, labels = defaultdict(list), defaultdict(list)
    for name, row in sources.items():
        label = row["text"]
        if indices_only or not label.isalnum():
            continue
        key = "raw" if row["split"] == "train" else "native"
        with Image.open(folder / name) as ink:
            pixels[key].append(_engine.fit_glyph(np.asarray(ink)))
        labels[key].append(_engine.DETAIL_LABELS.index(label))
    for row in pieces:
        if indices_only and row["kind"] not in ("single", "double"):
            continue
        filename = row["image"]
        if sources[row["paper"]]["split"] != row["split"]:
            raise ValueError(f"Paper split mismatch in {filename}")
        variants = ("flat", "paper") if row["split"] == "train" else ("textured",)
        for key in variants:
            path = folder / "flat" / filename if key == "flat" else folder / filename
            with Image.open(path) as image:
                for pos, (name, box) in enumerate(zip(row["ink"], row["boxes"], strict=True)):
                    item = sources[name]
                    if item["split"] != row["split"] or item["book"] != row["book"]:
                        raise ValueError(f"Ink source mismatch in {filename}")
                    if (indices_only and not pos) or not item["text"].isalnum():
                        continue
                    dest = key
                    if key == "textured" and pos and row["kind"] in ("single", "double"):
                        dest = "indices"
                    x, y, w, h = box
                    pixels[dest].append(normalize(image.crop((x-1, y-1, x+w+1, y+h+1))))
                    labels[dest].append(_engine.DETAIL_LABELS.index(item["text"]))
    return {k: (v, labels[k]) for k, v in pixels.items()}


def gtdb_data(rows, scale, papers, seed):
    # Identical reference and evaluation split to benchmark_book_glyphs.
    pixels, labels, reviewed = benchmark.examples(rows, scale)
    pixels = pixels[:, 0]
    train = pixels[reviewed]
    result = {"raw": (train, labels[reviewed]), "native": (pixels[~reviewed], labels[~reviewed])}
    rng = random.Random(seed)
    flat, textured = [], []
    for pixel in train:
        ink = Image.fromarray(np.rint(pixel*255).astype(np.uint8))
        for _ in range(3):
            paper, white = composite(ink, rng.choice(papers), rng, control=True)
            flat.append(normalize(white))
            textured.append(normalize(paper))
    result["flat"] = flat, np.repeat(labels[reviewed], 3)
    result["paper"] = textured, np.repeat(labels[reviewed], 3)
    return result


def metrics(data, predict):
    x, logits, truth = data
    correct = logits.argmax(1) == truth
    after = predict(x, logits).argmax(1) == truth
    return dict(total=len(truth), baseline=int(correct.sum()), matches=int(after.sum()),
                fixes=int((after & ~correct).sum()), regressions=int((correct & ~after).sum()))


def experiment(name, inputs, session, outputs, args):
    data = {k: encode(session, outputs, *v) for k, v in inputs.items()}
    tests = {k: v for k, v in data.items() if k not in ("raw", "flat", "paper")}
    if not tests or "paper" not in data:
        raise ValueError(f"{name} needs both training and evaluation crops. Increase --count.")
    references = data.get("raw", data["paper"])
    record = dict(book=name, references=len(references[2]), results={})
    if name.startswith("gtdb"):
        # Keep the original optimizer as a separate reference.
        x, z, y = data["raw"]
        def unit(a):
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)

        weights = benchmark.fit(unit(x), z, y)
        record["results"]["original_linear"] = {
            "native": metrics(data["native"], lambda x, z: z + unit(x) @ weights)}
    for view in ("raw", "flat", "paper"):
        if view not in data:
            continue
        batch = data[view]
        if view != "raw" and "raw" in data:
            batch = tuple(np.concatenate(parts) for parts in zip(data["raw"], batch, strict=True))
        for depth, hidden in enumerate(((), (64,), (64, 32)), 1):
            net = train(batch, hidden, args.seed)
            key = f"{view}_{depth}"
            with torch.no_grad():
                def predict(x, z):
                    return net(torch.from_numpy(x), torch.from_numpy(z)).numpy()
                record["results"][key] = {k: metrics(v, predict) for k, v in tests.items()}
                if view == "paper":
                    x, z, _ = batch
                    torch.onnx.export(net, (torch.from_numpy(x[:1]), torch.from_numpy(z[:1])),
                                      args.output / f"{name}-{key}.onnx", opset_version=17,
                                      input_names=["features", "logits"], output_names=["adapted"],
                                      dynamic_axes={k: {0: "batch"} for k in ("features", "logits", "adapted")})
    print(json.dumps(record), flush=True)
    (args.output / f"{name}.json").write_text(json.dumps(record, indent=2))


def main(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    session, outputs = benchmark.feature_session(args.model)
    sources = json.loads((args.djvu / "sources.json").read_text())
    if args.pool:
        papers = []
        for r in sources:
            if not r["text"] and r["split"] == "train":
                with Image.open(args.djvu / r["image"]) as image:
                    papers.append(image.convert("L"))
        books = benchmark.articles(args.pool)
        for book in ("ASENS_1997_367_384", "BSMF_1970_165_192"):
            for scale in (1, 6):
                samples = gtdb_data(books[book], scale, papers, args.seed)
                experiment(f"gtdb-{book}-{scale}", samples, session, outputs, args)
    pieces = json.loads((args.djvu / "pieces.json").read_text())
    if args.indices_only:
        # Pool small print across books to cover digits and letters that may
        # only occur on the reserved pages of a particular title.
        samples = djvu_data(args.djvu, {r["image"]: r for r in sources}, pieces, indices_only=True)
        experiment("shared-indices", samples, session, outputs, args)
        return
    for book in sorted({r["book"] for r in pieces}):
        refs = {r["image"]: r for r in sources if r["book"] == book or not r["text"]}
        samples = djvu_data(args.djvu, refs, [r for r in pieces if r["book"] == book])
        experiment(book, samples, session, outputs, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("djvu", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pool", type=Path, help="Optional aligned GTDB pool")
    modes.add_argument("--indices-only", action="store_true", help="Fit shared index heads only")
    parser.add_argument("--model", type=Path, default=Path("src/fastimr/models/inline-detail.onnx"))
    parser.add_argument("--seed", type=int, default=874)
    main(parser.parse_args())
