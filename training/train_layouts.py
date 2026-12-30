"""Adapt the display fragment CTC head, replaying the original TeX examples."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from export import export
from im2_fragments import distort
from teach_layouts import canonical
from scientific_train import update
from train import LineModel, cache, score


def verified_examples(root):
    """Distort hard examples only after teacher and source transcriptions agree."""
    leaves = root / "train" / "leaves"
    samples = json.loads((leaves / "labels.json").read_text())
    rows = json.loads((root / "train" / "layouts.json").read_text())
    verified = set()
    for line in (root / "teacher.jsonl").read_text().splitlines():
        record = json.loads(line)
        name = record["image"]
        if canonical(record["prediction"]) == canonical(rows[name]["text"]):
            verified.add(Path(name).stem)
    out = root / "verified"
    out.mkdir(exist_ok=True)
    labels = {}
    rng = np.random.default_rng(1807)
    for name, label in samples.items():
        if name.split("-")[0] in verified:
            with Image.open(leaves / name) as im:
                distort(im, rng).save(out / name)
            labels[name] = label
    print(len(verified), "teacher-confirmed hard displays", len(labels), "leaves", flush=True)
    (out / "labels.json").write_text(json.dumps(labels))
    return out


def fit(root, display, output, epochs):
    torch.set_num_threads(2)
    torch.manual_seed(1803)
    rng = random.Random(1803)
    model = LineModel()
    model.transfer(fragments=True, source="fragments.onnx")
    validation = [cache(model, folder) for folder in (root / "dev" / "leaves", display / "dev", root / "im2-dev")]
    train = cache(model, root / "train" / "leaves", rng)
    train.extend(cache(model, root / "im2-train", rng))
    train.extend(cache(model, verified_examples(root), rng))
    for folder in [display / "train", *sorted(display.glob("limits-*"))]:
        train.extend(cache(model, folder, rng))
    print("training examples", sum(len(y) for _, y in train), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006)
    checkpoint = root / "adapted.pt"
    best = -1
    for epoch in range(epochs+1):
        loss = update(model.train(), optimizer, train, rng) if epoch else 0
        scores = [score(model.eval(), data) for data in validation]
        print(epoch, round(loss, 5), scores, flush=True)
        quality = sum(n/total for n, total in scores)
        if quality > best:
            best = quality
            torch.save(model.state_dict(), checkpoint)
    export(checkpoint, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("display", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    fit(args.layouts, args.display, args.output, args.epochs)
