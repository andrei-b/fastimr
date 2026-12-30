"""Adapt an expression checkpoint to alternate script printing with replay."""
import argparse
from pathlib import Path
import random

import torch

from export import export
from fastimr import _expression as expr, _scientific as sci
from scientific_train import cache, update
from train import LineModel, score


def extend(root, shards):
    torch.manual_seed(514)
    torch.set_num_threads(2)
    rng = random.Random(514)
    model = LineModel()
    model.head = torch.nn.Linear(model.head.in_features, len(expr.SYMBOLS))
    model.load_state_dict(torch.load(root / "best.pt", map_location="cpu", weights_only=True))
    model.features.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0013)
    dev = cache(model, root / "dev")
    alternate = cache(model, root / "alt-dev")
    best = -1
    for i in range(shards):
        if i in (2, 4):
            optimizer.param_groups[0]["lr"] *= .55
        data = cache(model, root / f"alt-train-{i:03}") + cache(model, root / f"train-{i:03}")
        for epoch in range(2):
            loss = update(model, optimizer, data, rng)
            base = score(model, dev)[0]
            extra = score(model, alternate)[0]
            print(i, epoch, round(loss, 4), base, extra, flush=True)
            if 2*base + extra > best:
                best = 2*base + extra
                torch.save(model.state_dict(), root / "extended.pt")
    # Retain some of the first checkpoint to preserve base-font precision.
    original = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    adapted = torch.load(root / "extended.pt", map_location="cpu", weights_only=True)
    blended = {key: value.lerp(adapted[key], .90) if value.is_floating_point() else value
               for key, value in original.items()}
    torch.save(blended, root / "blended.pt")
    export(root / "blended.pt", root / "extended.onnx", expr.SYMBOLS, sci.WIDTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--shards", type=int, default=6)
    args = parser.parse_args()
    extend(args.data, args.shards)
