"""Revisit both expression fonts at the heights used by the CPU reader."""
import argparse
import math
from pathlib import Path
import random

import torch

from export import export
from fastimr import _expression as expr, _scientific as sci
from scientific_train import cache, update
from train import LineModel, score


def refine(root, output):
    torch.manual_seed(522)
    torch.set_num_threads(2)
    rng = random.Random(522)
    model = LineModel()
    model.head = torch.nn.Linear(model.head.in_features, len(expr.SYMBOLS))
    model.transfer(fragments=True, source=(root / "extended.onnx").resolve())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)

    def heights():
        while True:
            yield rng.choice((20, 22, 24, 24, 26, 26, 28))

    validation = [cache(model, root / name, heights=heights()) for name in ("dev", "alt-dev")]
    baseline = [score(model, data)[0] for data in validation]
    print("baseline", baseline, flush=True)
    # Detect inconsistent CPU training and inference kernels before updating
    # the model (e.g. a thread limit lower than torch.get_num_threads()).
    probe = validation[0][0][0][:16]
    with torch.no_grad():
        expected = model.decode(probe)
    torch.testing.assert_close(model.decode(probe), expected, atol=1e-4, rtol=1e-4)
    best = sum(baseline)
    checkpoint = output.with_suffix(".pt")
    pairs = [(6, 0), (7, 1), (8, 2), (9, 3), (10, 4), (11, 5), (12, 0), (13, 1), (4, 2), (5, 3)]
    for i, (general, alternate) in enumerate(pairs):
        if i in (4, 8):
            optimizer.param_groups[0]["lr"] *= .55
        folders = (f"train-{general:03}", f"alt-train-{alternate:03}")
        data = []
        for folder in folders:
            data.extend(cache(model, root / folder, heights=heights()))
        for epoch in range(2):
            loss = update(model, optimizer, data, rng)
            if not math.isfinite(loss):
                raise ValueError("Non-finite training loss")
            exact = [score(model, v)[0] for v in validation]
            print(i, epoch, round(loss, 4), exact, flush=True)
            if sum(exact) > best:
                best = sum(exact)
                torch.save(model.state_dict(), checkpoint)
    if best <= sum(baseline):
        raise ValueError("No checkpoint improved on the initial development score")
    export(checkpoint, output, expr.SYMBOLS, sci.WIDTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refine(args.data, args.output)
