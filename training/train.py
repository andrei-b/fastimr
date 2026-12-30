"""Transfer the inline feature extractor to a wider single-line CTC reader."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import onnx
from onnx import numpy_helper
from PIL import Image, ImageFilter
import torch
from torch import nn
import torch.nn.functional as F

from fastimr import _engine, _line


class LineModel(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for n, pool in [(16, (2, 2)), (32, (2, 2)), (64, (2, 1)), (96, (2, 1))]:
            layers.extend([nn.Conv2d(channels, n, 3, padding=1), nn.ReLU(), nn.MaxPool2d(pool)])
            channels = n
        self.features = nn.Sequential(*layers)
        self.sequence = nn.LSTM(192, 96, batch_first=True, bidirectional=True)
        self.head = nn.Linear(192, len(_line.SYMBOLS))

    def encode(self, image):
        return self.features(image).flatten(1, 2).transpose(1, 2)

    def decode(self, features):
        return self.head(self.sequence(features)[0])

    def forward(self, image):
        return self.decode(self.encode(image))

    @torch.no_grad()
    def transfer(self, fragments=False, source=None):
        path = Path(_engine.__file__).parent / "models"
        path /= source or ("line.onnx" if fragments else "inline-book-paired.onnx")
        graph = onnx.load(path).graph
        tensors = {x.name: torch.from_numpy(numpy_helper.to_array(x).copy()) for x in graph.initializer}
        convs = [n for n in graph.node if n.op_type == "Conv"]
        for layer, node in zip(self.features[::3], convs[:4], strict=True):
            layer.weight.copy_(tensors[node.input[1]])
            layer.bias.copy_(tensors[node.input[2]])
        self.features.requires_grad_(False)
        # ONNX stores LSTM gates in IOFC order. PyTorch uses IFGO.
        lstm = next(n for n in graph.node if n.op_type == "LSTM")
        w, r, b = [tensors[k] for k in lstm.input[1:4]]
        for i, suffix in enumerate(["", "_reverse"]):
            for name, value in zip(["weight_ih", "weight_hh", "bias_ih", "bias_hh"],
                                   [w[i], r[i], *b[i].chunk(2)], strict=True):
                gates = value.chunk(4)
                getattr(self.sequence, name + "_l0" + suffix).copy_(torch.cat([gates[j] for j in (0, 2, 3, 1)]))
        # Start with the shared baseline glyph logits, leaving the new classes trainable.
        matrix = next(n for n in graph.node if n.op_type == "MatMul")
        weight = tensors[matrix.input[1]].T
        if fragments:
            self.head.weight.copy_(weight)
            self.head.bias.copy_(tensors["head.bias"])
            return
        for i, char in enumerate(_line.SYMBOLS):
            if i == 0 or char in _engine.GLYPHS:
                idx = 0 if i == 0 else 1 + _engine.GLYPHS.index(char)
                self.head.weight[i].copy_(weight[idx])
                self.head.bias[i].copy_(tensors["glyph.bias"][idx])


@torch.no_grad()
def cache(model, root, rng=None, exclude=()):
    buckets = defaultdict(list)
    for name, text in json.loads((root / "labels.json").read_text()).items():
        if text in exclude:
            continue
        label = [_line.SYMBOLS.index(x) for x in re.findall(r"[_^]\{.\}|.", text)]
        with Image.open(root / name) as image:
            height = 26
            if rng:
                height = rng.choice([22, 24, 26, 26, 26, 28])
                if rng.random() < .35:
                    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .55)))
            pixels = _line.prepare(image, height)
        if pixels is None:
            raise ValueError(f"Unusable training or validation crop: {root / name}")
        buckets[pixels.shape[-1]].append((pixels, label))
    cached = []
    for data in buckets.values():
        images, labels = zip(*data)
        features = [model.encode(x) for x in torch.from_numpy(np.stack(images)).split(64)]
        cached.append((torch.cat(features), labels))
    return cached


def batches(data, rng=None):
    chunks = []
    for features, labels in data:
        order = list(range(len(labels)))
        if rng:
            rng.shuffle(order)
        for i in range(0, len(order), 48):
            chunks.append((features, labels, order[i:i+48]))
    if rng:
        rng.shuffle(chunks)
    for features, labels, indices in chunks:
        yield features[indices], [labels[i] for i in indices]


@torch.no_grad()
def score(model, data):
    correct = total = 0
    for features, labels in batches(data):
        best = model.decode(features).argmax(-1)
        for path, target in zip(best, labels, strict=True):
            ids = [i for i in path.unique_consecutive().tolist() if i]
            correct += ids == target
            total += 1
    return correct, total


def train(args):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(42)
    rng = random.Random(42)
    model = LineModel()
    model.transfer(args.fragments)
    train_dir = args.data / "train"
    training_labels = set(json.loads((train_dir / "labels.json").read_text()).values())
    limits = sorted(args.data.glob("limits-*")) if args.fragments else []
    for folder in limits:
        training_labels.update(json.loads((folder / "labels.json").read_text()).values())
    dev = cache(model, args.data / "dev", exclude=training_labels)
    data = cache(model, train_dir, rng)
    for folder in limits:
        data.extend(cache(model, folder, rng))
    if args.mixed:
        data.extend(cache(model, args.data / "mixed", rng))
        dev.extend(cache(model, args.data / "validation"))
    print("cached", sum(len(y) for _, y in data), int(time.monotonic() - start), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001 if args.fragments else .002)
    checkpoint = "fragments.pt" if args.fragments else "mixed.pt" if args.mixed else "line.pt"
    best = -1
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for features, labels in batches(data, rng):
            logits = model.decode(features)
            loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
                              torch.tensor([c for row in labels for c in row]),
                              [logits.size(1)] * len(labels), [len(row) for row in labels])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        exact, total = score(model, dev)
        print(epoch+1, round(float(np.mean(losses)), 4), exact, total, int(time.monotonic()-start), flush=True)
        if exact > best:
            best = exact
            torch.save(model.state_dict(), args.data / checkpoint)
        if epoch + 1 in (8, 15):
            optimizer.param_groups[0]["lr"] *= .4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mixed", action="store_true")
    mode.add_argument("--fragments", action="store_true")
    train(parser.parse_args())
