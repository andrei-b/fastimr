"""Refine the line decoder on longer equations without changing short-crop weights."""
import argparse
import math
from pathlib import Path
import random

import torch

from export import export
from fastimr import _line
from long_formulas import formula
from render import typeset
from scientific_train import update
from train import LineModel, cache, score


def equations(folder, count, seed):
    rng = random.Random(seed)

    def atom():
        digit = str(rng.randrange(1, 10))
        if rng.random() < .18:
            return str(rng.randrange(100))
        base = rng.choice("abcdefghijklmnopqrstuvwxyzABCXYZαβγλμωθ")
        coeff = rng.choice(["", "", digit])
        script = rng.choice(["", "", "", "_{i}", "^{2}", "_{n}", "^{3}",
                             rng.choice("_^") + "{" + rng.choice("0123456789ijkmn") + "}"])
        return coeff + base + script

    def side():
        terms = [atom() for _ in range(rng.randint(3, 8))]
        return terms[0] + "".join(rng.choice("++--×") + t for t in terms[1:])

    labels = {}
    for i in range(count):
        if i % 4 == 0:
            expr = formula(rng, "algebra")
        else:
            expr = side() + rng.choice("=====<>≤≥") + side()
        labels[f"{i:05}.png"] = expr
    typeset(folder, labels, rng, page_width=1100)


def train(root, output):
    torch.manual_seed(907)
    torch.set_num_threads(2)
    rng = random.Random(907)
    model = LineModel()
    model.transfer(fragments=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    equations(root / "dev", 160, 907)
    equations(root / "train", 1600, 908)
    dev = cache(model, root / "dev")
    data = cache(model, root / "train", rng)
    baseline = best = score(model, dev)[0]
    print("baseline", best, flush=True)
    checkpoint = root / "wide.pt"
    for epoch in range(8):
        if epoch in (3, 6):
            optimizer.param_groups[0]["lr"] *= .5
        loss = update(model, optimizer, data, rng)
        if not math.isfinite(loss):
            raise ValueError("Non-finite training loss")
        exact = score(model, dev)[0]
        print(epoch, round(loss, 4), exact, flush=True)
        if exact > best:
            best = exact
            torch.save(model.state_dict(), checkpoint)
    if best <= baseline:
        raise ValueError("No validation improvement")
    export(checkpoint, output, max_width=_line.WIDTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.data, args.output)
