"""Fine-tune a wider CTC head. Only one shard of image features is resident."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from export import export
from fastimr import _scientific as sci
from train import LineModel, batches, score


@torch.no_grad()
def cache(model, folder, *, heights=None):
    buckets = defaultdict(list)
    for name, ids in json.loads((folder / "targets.json").read_text()).items():
        with Image.open(folder / name) as image:
            x = sci.prepare(image, next(heights)) if heights is not None else sci.prepare(image)
        if x is None or x.shape[-1] // 4 < len(ids) + sum(a == b for a,b in zip(ids, ids[1:])):
            raise ValueError(f"Bad CTC crop: {folder / name}")
        buckets[x.shape[-1]].append((x, ids))
    result = []
    for group in buckets.values():
        images, labels = zip(*group)
        tensors = [model.encode(x) for x in torch.from_numpy(np.stack(images)).split(48)]
        result.append((torch.cat(tensors), labels))
    return result


def update(model, optimizer, data, rng):
    losses = []
    for x, y in batches(data, rng):
        logits = model.decode(x)
        loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
                          torch.tensor([v for row in y for v in row]),
                          [logits.size(1)] * len(y), [len(row) for row in y])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def train(root, shards, wait, *, expressions=False):
    torch.manual_seed(505)
    torch.set_num_threads(2)
    rng = random.Random(505)
    model = LineModel()
    symbols = sci.SYMBOLS
    name = "scientific.onnx"
    if expressions:
        from fastimr import _expression
        symbols = _expression.SYMBOLS
        name = "expression.onnx"
        model.head = nn.Linear(model.head.in_features, len(sci.SYMBOLS))
        model.transfer(fragments=True, source="scientific.onnx")
    else:
        model.transfer(fragments=True)
    old = model.head
    model.head = nn.Linear(old.in_features, len(symbols))
    with torch.no_grad():
        model.head.weight[:old.out_features].copy_(old.weight)
        model.head.bias[:old.out_features].copy_(old.bias)
        model.head.bias[old.out_features:].fill_(-2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025)
    dev = cache(model, root / "dev")
    best = -1
    started = time.monotonic()
    decay = (6, 11) if expressions else (18, 38)
    for i in range(shards):
        folder = root / f"train-{i:03}"
        until = time.monotonic() + wait
        while not (folder / "targets.json").exists() and time.monotonic() < until:
            time.sleep(2)
        data = cache(model, folder)
        if i in decay:
            optimizer.param_groups[0]["lr"] *= .45
        for epoch in range(3 if i < 4 else 2 if expressions else 1):
            loss = update(model, optimizer, data, rng)
            exact, total = score(model, dev)
            print(i, epoch, round(loss, 4), exact, total, int(time.monotonic()-started), flush=True)
            if exact > best:
                best = exact
                torch.save(model.state_dict(), root / "saving.pt")
                (root / "saving.pt").replace(root / "best.pt")
    export(root / "best.pt", root / name, symbols, sci.WIDTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--expressions", action="store_true", help="Adapt scientific weights for expressions in text")
    parser.add_argument("--shards", type=int)
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for each render shard")
    args = parser.parse_args()
    train(args.data, args.shards or (14 if args.expressions else 50), args.wait, expressions=args.expressions)
