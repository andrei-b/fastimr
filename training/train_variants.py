"""Train a small verifier for letterforms and common non-math lookalikes."""
import argparse
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import onnx
from PIL import Image, ImageFilter, ImageFont, ImageOps
import torch
from torch import nn
import torch.nn.functional as F

from fastimr import _engine, _special, _variants
from train_alphabet import render
from train_print import checked, degrade


# The last output covers other characters. It is not a style prediction.
OTHER = "abcfknprstuvwzABCFGLKZθζξφϕσρπηδγαβνλωψκμ∞∫∂+-<>="


def sources(roots, fonts):
    printed, scanned = defaultdict(list), defaultdict(list)
    labels = {_special.tex(c): c for c in _variants.LABELS[:-1]}
    labels[r"\mathcal{Y}"] = "𝒴"
    negatives = {_special.tex(c) for c in OTHER}
    for path in roots:
        for label, images in checked(path).items():
            if label in labels or label in negatives:
                scanned[labels.get(label, "?")].extend(images)
    for path, style in sorted(fonts):
        charmap = {c: c for c in _variants.LABELS[:-1]}
        charmap.update(dict.fromkeys(OTHER, "?"))
        charmap.update({"𝐗": "X", "𝑋": "X", "𝑥": "x", "𝜒": "χ", "𝝌": "𝛘",
                        "𝑦": "y", "𝑌": "Y", "𝓨": "𝒴"})
        if style == "script":
            charmap = dict.fromkeys("Y𝒴𝓨", "𝒴")
        elif style in ("bold", "bold-italic"):
            charmap.update(x="𝒙" if style == "bold-italic" else "𝐱", χ="𝛘")
        for size in (33, 54, 80, 104):
            font = ImageFont.truetype(str(path), size)
            missing = bytes(font.getmask("\U0010ffff"))
            for char, label in charmap.items():
                if bytes(font.getmask(char)) == missing:
                    continue
                tile = render(font, char)
                if tile is not None and min(tile.size) >= 3:
                    printed[label].append(tile)
    if missing := sorted(set(_variants.LABELS) - printed.keys()):
        raise ValueError(f"Missing font examples for {missing}")
    for char in _variants.LABELS:
        print(char, len(printed[char]), "printed", len(scanned[char]), "reviewed")
    return printed, scanned


def augment(tile, rng):
    if rng.random() < .21:
        return degrade(tile, rng)
    ink = ImageOps.expand(tile, rng.randint(3, 8))
    damage = rng.random()
    if damage < .12 and tile.height > 38:
        ink = ink.filter(ImageFilter.MaxFilter(3))
    if damage > .94 and tile.height > 52:
        ink = ink.filter(ImageFilter.MinFilter(3))
    ink = ink.rotate(rng.uniform(-2.2, 2.2), resample=Image.Resampling.BICUBIC)
    scale = rng.uniform(14, 49) / ink.height
    size = max(5, round(scale*ink.width*rng.uniform(.94, 1.07))), round(scale*ink.height)
    ink = ink.resize(size, Image.Resampling.LANCZOS)
    if rng.random() < .34:
        ink = ink.filter(ImageFilter.GaussianBlur(rng.uniform(.12, .55)))
    if rng.random() < .35:
        threshold = rng.randint(65, 145)
        ink = ink.point(lambda v: 255 if v > threshold else 0)
    threshold = rng.randint(45, 154)
    box = ink.point(lambda v: 255 if v >= threshold else 0).getbbox()
    return _engine.fit_glyph(np.asarray(ink.crop(box))) if box else None


def samples(printed, scanned, rng, count):
    pixels, labels = [], []
    for i, label in enumerate(_variants.LABELS):
        for _ in range(count * (3 if label == "?" else 1)):
            bank = scanned if scanned[label] and rng.random() < .56 else printed
            tile = rng.choice(bank[label])
            ink = augment(tile, rng) if rng.random() < .88 else _engine.fit_glyph(np.asarray(tile))
            if ink is not None:
                pixels.append(ink)
                labels.append(i)
    return torch.from_numpy(np.stack(pixels))[:, None], torch.tensor(labels)


class Variants(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for before, after in ((1, 16), (16, 24), (24, 40)):
            layers.extend((nn.Conv2d(before, after, 3, padding=1, bias=False),
                           nn.BatchNorm2d(after), nn.ReLU(), nn.MaxPool2d(2)))
        layers.extend((nn.Conv2d(40, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU()))
        self.model = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.15),
                                   nn.Linear(48*9, len(_variants.LABELS)))

    def forward(self, ink):
        logits = self.model(ink)
        return logits if self.training else logits.softmax(dim=1)


def export(model, inputs, path):
    torch.onnx.export(model.eval(), inputs[:2], path, input_names=["ink"], output_names=["scores"],
                      opset_version=17, dynamic_axes={"ink": {0: "batch"}, "scores": {0: "batch"}})
    net = onnx.load(path)
    onnx.helper.set_model_props(net, {"labels": _variants.LABELS})
    onnx.checker.check_model(net)
    onnx.save(net, path)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.output.mkdir(exist_ok=True, parents=True)
    fonts = [(path, style) for style, paths in (("normal", args.typeface), ("bold", args.bold),
             ("bold-italic", args.bold_italic), ("script", args.script)) for path in paths]
    printed, scanned = sources(args.reviewed, fonts)
    model = Variants()
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.0004)
    for epoch in range(1, args.epochs + 1):
        model.train()
        x, y = samples(printed, scanned, rng, args.count)
        hits = 0
        for ids in torch.randperm(len(x)).split(128):
            batch = x[ids]
            pred = model(batch + .023*torch.randn_like(batch))
            loss = F.cross_entropy(pred, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            hits += (pred.argmax(1) == y[ids]).sum().item()
        schedule.step()
        print(epoch, len(x), round(hits/len(x), 4), flush=True)
        if epoch == args.epochs or (epoch >= 6 and epoch % 3 == 0):
            export(model, x, args.output / f"variant-{epoch}.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewed", type=Path, action="append", default=[],
                        help="Directory with a reviewed training index. May be repeated.")
    for name in ("typeface", "bold", "bold-italic", "script"):
        parser.add_argument("--" + name, type=Path, action="append", default=[],
                            help="Font file for this face. May be repeated.")
    parser.add_argument("--count", type=int, default=420, help="Examples per class per epoch")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3307)
    options = parser.parse_args()
    if min(options.epochs, options.threads, options.count) <= 0:
        parser.error("Training sizes must be positive")
    train(options)
