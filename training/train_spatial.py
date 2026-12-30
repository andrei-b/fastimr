"""Fit FastIMR's 2D residual block against the full autoregressive LaTeX loss."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spatial_data import load_model


class SpatialAdapter(nn.Module):
    """Mix local horizontal and vertical context before decoder cross-attention."""

    def __init__(self, width=32):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.down = nn.Conv2d(768, width, 1)
        self.neighbors = nn.Conv2d(width, width, 3, padding=1)
        self.up = nn.Conv2d(width, 768, 1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, grid):
        x = self.norm(grid).transpose(1, 2).reshape(-1, 768, 6, 21)
        x = F.gelu(self.down(x))
        update = self.up(x + F.gelu(self.neighbors(x)))
        return grid + update.flatten(2).transpose(1, 2)


def read_cache(cache):
    data = {"train": [], "dev": []}
    for row in json.loads((cache / "records.json").read_text()):
        with np.load(cache / row["features"], allow_pickle=False) as record:
            data[row["split"]].append((torch.from_numpy(record["grid"]), torch.from_numpy(record["ids"])))
    if not all(data.values()):
        raise ValueError("Both training and development examples are required")
    return data


def run(decoder, adapter, data, optimizer=None):
    total_loss = correct = tokens = 0
    adapter.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for grid, ids in data:
            logits = decoder(input_ids=ids[:, :-1], encoder_hidden_states=adapter(grid), use_cache=False).logits
            target = ids[:, 1:]
            loss = F.cross_entropy(logits[0], target[0])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
                optimizer.step()
            total_loss += loss.item() * target.numel()
            correct += (logits.detach().argmax(-1) == target).sum().item()
            tokens += target.numel()
    return total_loss / tokens, correct / tokens


def train(source, weights, cache, out, epochs):
    torch.manual_seed(606)
    torch.set_num_threads(3)
    rng = random.Random(606)
    data = read_cache(cache)
    print("counts", {name: len(rows) for name, rows in data.items()}, flush=True)
    decoder = load_model(source, weights).decoder
    adapter = SpatialAdapter()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.0006)
    best = float("inf")
    for epoch in range(epochs+1):
        if epoch:
            rng.shuffle(data["train"])
            print("train", epoch, run(decoder, adapter, data["train"], optimizer), flush=True)
        loss, accuracy = run(decoder, adapter, data["dev"])
        print("dev", epoch, loss, accuracy, flush=True)
        if loss < best:
            best = loss
            np.savez(out, **{k: v.detach().numpy() for k, v in adapter.state_dict().items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "cache", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args.source, args.weights, args.cache, args.out, args.epochs)
