"""Adapt a private candidate on verified crops mixed with synthetic replay."""
import argparse
from pathlib import Path
import random

import torch

from export import export
from fastimr import _scientific as sci
from scientific_train import cache, update
from train import LineModel, score


def adapt(verified, replay, out):
    if out.exists():
        raise FileExistsError("Choose a new directory for the candidate model")
    torch.manual_seed(508)
    torch.set_num_threads(2)
    rng = random.Random(508)
    model = LineModel()
    model.head = torch.nn.Linear(192, len(sci.SYMBOLS))
    model.transfer(fragments=True, source="scientific.onnx")
    samples = cache(model, verified)
    if not samples:
        raise ValueError("No compatible, verified corrections")
    data = cache(model, replay / "train-000")
    dev = cache(model, replay / "dev")
    count = sum(len(labels) for _,labels in samples)
    data.extend(samples * min(8, max(1, 200 // count)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00015)
    out.mkdir(mode=0o700, parents=True)
    for epoch in range(4):
        print(epoch, "development", score(model, dev), "training corrections", score(model, samples), flush=True)
        if epoch < 3:
            update(model, optimizer, data, rng)
    torch.save(model.state_dict(), out / "candidate.pt")
    export(out / "candidate.pt", out / "scientific.onnx", sci.SYMBOLS, sci.WIDTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    adapt(args.verified, args.replay, args.out)
