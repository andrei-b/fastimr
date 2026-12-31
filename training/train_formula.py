"""Fine-tune a sequence reader with one CTC target per complete scan composite."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from benchmark_chains import distance
from export import export
from fastimr import _display, _formula as fm, _line
from train import LineModel


def manifests(folders):
    data = defaultdict(list)
    articles, expressions = {}, {}
    for root in folders:
        for split in ("train", "dev", "test"):
            folder = root / split
            records = json.loads((folder / "layouts.json").read_text())
            for name, rec in records.items():
                target = tuple(fm.tokens(rec["text"]))
                if expressions.setdefault(target, split) != split:
                    raise ValueError(f"Formula repeated across splits in {folder / name}")
                for source in rec["sources"]:
                    article = source.split("/")[0]
                    if article != "TeX" and articles.setdefault(article, split) != split:
                        raise ValueError(f"Overlapping article {article}")
                if split != "test":
                    data[split].append((folder / name, rec["family"], target))
    return data


def prepare(path, family, target, height):
    with Image.open(path) as image:
        if family == "chain":
            crop = _line.prepare_equation(image)
            parts = [crop] if crop else None
        else:
            layout = _display.prepare(image)
            parts = layout.tokens if layout and not layout.is_matrix else None
        seq = fm.strip(parts, height) if parts else None
    if not seq or not seq.aligned(target):
        return None
    indices = [fm.INDEX[s] for s in target]
    if len(indices) + sum(a == b for a, b in zip(indices, indices[1:])) > seq.pixels.shape[-1]//4:
        return None
    return seq.pixels, indices, seq.markers


@torch.no_grad()
def cache(model, rows, rng=None):
    buckets = defaultdict(list)
    used = Counter()
    for path, family, target in rows:
        height = rng.choice((22, 24, 26, 26, 28)) if rng else 26
        item = prepare(path, family, target, height)
        if item is not None:
            buckets[item[0].shape[-1]].append(item)
            used[family] += 1
    print("prepared", sum(used.values()), "/", len(rows), dict(used), flush=True)
    data = []
    for width, items in sorted(buckets.items()):
        pixels, targets, markers = zip(*items, strict=True)
        images = torch.from_numpy(np.stack(pixels))
        features = torch.cat([model.encode(x) for x in images.split(12)])
        fixed = torch.full((len(items), width//4), -1, dtype=torch.long)
        for i, marks in enumerate(markers):
            for t, symbol in marks.items():
                fixed[i, t] = fm.INDEX[symbol]
                fixed[i, t+1] = 0
        data.append((features, targets, fixed))
        items.clear()
    if not data:
        raise ValueError("No complete formulas for this split")
    return data


def batches(data, rng):
    chunks = []
    for features, targets, markers in data:
        order = list(range(len(targets)))
        if rng:
            rng.shuffle(order)
        for start in range(0, len(order), 24):
            chunks.append((features, targets, markers, order[start:start+24]))
    if rng:
        rng.shuffle(chunks)
    for features, targets, markers, idx in chunks:
        yield features[idx], [targets[i] for i in idx], markers[idx]


def run(model, data, optimizer=None, rng=None):
    model.train(optimizer is not None)
    loss_sum = hits = errors = total = symbols = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, targets, fixed in batches(data, rng):
            logits = model.decode(x)
            # Structural markers from the parser anchor the alignment. All
            # operand and symbol pixels contribute to a single sequence loss.
            chosen = fixed >= 0
            logits[chosen] = F.one_hot(fixed[chosen], len(fm.SYMBOLS)).float()*40
            loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
                              torch.tensor([v for row in targets for v in row]),
                              [logits.size(1)] * len(targets), [len(row) for row in targets])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite formula loss")
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optimizer.step()
            else:
                for path, target in zip(logits.argmax(-1), targets, strict=True):
                    guess = [i for i in path.unique_consecutive().tolist() if i]
                    hits += guess == target
                    errors += distance(target, guess)
                    symbols += len(target)
            loss_sum += len(targets)*loss.item()
            total += len(targets)
    if optimizer:
        return loss_sum / total
    print("dev", hits, "/", total, "token error", round(errors/symbols, 5),
          "loss", round(loss_sum/total, 5), flush=True)
    return hits/total - errors/symbols


def train(folders, work, output, epochs):
    torch.manual_seed(1303)
    torch.set_num_threads(2)
    rng = random.Random(1303)
    work.mkdir(parents=True, exist_ok=True)
    data = manifests(folders)
    model = LineModel()
    model.transfer(fragments=True, source="adapted.onnx")
    head = nn.Linear(192, len(fm.SYMBOLS))
    with torch.no_grad():
        head.bias.fill_(-3.)
        head.weight[:len(_line.SYMBOLS)].copy_(model.head.weight)
        head.bias[:len(_line.SYMBOLS)].copy_(model.head.bias)
    model.head = head
    dev = cache(model, data["dev"])
    best = run(model, dev)
    training = cache(model, data["train"], rng)
    # Keep the transferred sequence model close to its original solution
    # while the new operator rows in the output layer learn from scratch.
    optimizer = torch.optim.AdamW([{"params": model.sequence.parameters(), "lr": .0006},
                                   {"params": model.head.parameters(), "lr": .002}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    checkpoint = work / "formula.pt"
    improved = False
    for epoch in range(epochs):
        loss = run(model, training, optimizer, rng)
        schedule.step()
        print("epoch", epoch+1, "loss", round(loss, 5), end=" ", flush=True)
        quality = run(model, dev)
        if quality > best:
            best = quality
            improved = True
            torch.save(model.state_dict(), checkpoint)
    if not improved:
        raise ValueError("No validation gain")
    export(checkpoint, output, fm.SYMBOLS, fm.LIMIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("src/fastimr/models/formula.onnx"))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    train(args.folders, args.work, args.output, args.epochs)
