"""Fit an auxiliary inline CTC reader, retaining the original expression reader."""
import argparse
import math
from pathlib import Path
import random

import torch

from export import export
from fastimr import _expression as expr, _scan
from scientific_train import cache, update
from train import LineModel, score


def initialize():
    model = LineModel()
    model.head = torch.nn.Linear(192, len(expr.SYMBOLS))
    model.transfer(fragments=True, source="expression.onnx")
    head = torch.nn.Linear(192, len(_scan.SYMBOLS))
    with torch.no_grad():
        head.weight[:len(expr.SYMBOLS)].copy_(model.head.weight)
        head.bias[:len(expr.SYMBOLS)].copy_(model.head.bias)
        for i in range(len(expr.SYMBOLS), len(_scan.SYMBOLS)):
            symbol = _scan.SYMBOLS[i]
            # Start new indices from the existing positional classes.
            indices = [expr.INDEX[symbol[0]+"{"+c+"}"] for c in "ijkmn"]
            head.weight[i].copy_(model.head.weight[indices].mean(0))
            head.bias[i].copy_(model.head.bias[indices].mean() - 2.)
    model.head = head
    return model


def train(data, replay, output, epochs):
    torch.manual_seed(763)
    torch.set_num_threads(2)
    rng = random.Random(763)
    model = initialize()

    def heights():
        while True:
            yield rng.choice([20, 22, 24, 26, 28])

    validation = [cache(model, path, heights=heights())
                  for path in (data / "dev", replay / "dev", replay / "alt-dev")]
    examples = []
    for path in (data / "train", replay / "train-013", replay / "alt-train-005"):
        examples.extend(cache(model, path, heights=heights()))
        print(path.name, sum(len(labels) for _, labels in examples), "cumulative crops", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best = -1
    checkpoint = data / "scan.pt"
    for epoch in range(epochs+1):
        if epoch == 3:
            optimizer.param_groups[0]["lr"] *= .5
        loss = update(model.train(), optimizer, examples, rng) if epoch else 0
        if not math.isfinite(loss):
            raise ValueError("Non-finite CTC loss")
        scores = [score(model.eval(), v) for v in validation]
        # The scan reader is a second opinion for expressions and scripts.
        quality = sum(w*n/m for w, (n, m) in zip((4, 1, 1), scores, strict=True))
        print(epoch, round(loss, 5), scores, round(quality, 5), flush=True)
        if quality > best:
            best = quality
            torch.save(model.state_dict(), checkpoint)
    export(checkpoint, output, _scan.SYMBOLS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    train(args.data, args.replay, args.output, args.epochs)
