"""Train the print classifier from checked glyphs, GTDB train pieces and fonts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import onnx
from PIL import Image, ImageFilter, ImageFont, ImageOps
import torch
from torch import nn

from fastimr import _engine, _notation, _print, _special
from train_alphabet import render


def checked(root):
    """The reviewed set uses light ink on black, cropped to its bounding box."""
    pool = defaultdict(list)
    for rec in json.loads((root / "index.json").read_text()):
        if rec["split"] != "train":
            continue
        label = rec["label"]
        if label not in _print.LABELS or label == _notation.OTHER:
            raise ValueError(f"Unknown print glyph {label!r}")
        with Image.open(root / rec["image"]) as im:
            pool[label].append(im.convert("L"))
    return pool


def pieces(roots):
    pool = defaultdict(list)
    for root in roots:
        for rec in json.loads((root / "pieces.json").read_text()):
            if rec["split"] != "train":
                continue
            c = rec["text"]
            label = _special.tex(c) if len(c) == 1 and c in _print._PLAIN and c != "?" else _notation.OTHER
            with Image.open(root / rec["image"]) as im:
                ink = ImageOps.invert(im.convert("L"))
            box = ink.point(lambda v: 255 if v > 65 else 0).getbbox()
            if box:
                pool[label].append(ink.crop(box))
    return pool


def printed(root):
    styles = {"mathfrak": ("Fraktur-Regular", "Fraktur-Bold"),
              "mathbb": ("AMS-Regular",),
              "mathcal": ("Caligraphic-Regular", "Caligraphic-Bold", "Script-Regular")}
    regular = ("Math-Italic", "Math-BoldItalic", "Main-Regular", "Main-Italic", "Main-Bold",
               "AMS-Regular", "Size1-Regular", "Size2-Regular")
    fonts = {name: ImageFont.truetype(str(root / f"MathJax_{name}.otf"), 64)
             for name in set(regular).union(*styles.values())}
    pool = defaultdict(list)
    for c in _print._PLAIN + "".join(_print._EXTRA):
        char = {"'": "′", "-": "−"}.get(c, c)
        for name in regular:
            if (im := render(fonts[name], char)) is not None:
                pool[_print._EXTRA.get(c, _special.tex(c))].append(im)
    for label in _print._STYLED:
        style, c = label[1:-1].split("{")
        for name in styles[style]:
            if (im := render(fonts[name], c)) is not None:
                pool[label].append(im)
    return pool


def degrade(im, rng):
    """Apply print damage before simulating different scan pitches and phases."""
    im = ImageOps.expand(im, tuple(rng.randint(3, 8) for _ in range(4)))
    morph = rng.random()
    if morph < .25 and im.height >= 25:
        im = im.filter(ImageFilter.MaxFilter(3))
    elif morph < .31 and im.height >= 38:
        im = im.filter(ImageFilter.MinFilter(3))
    im = im.rotate(rng.uniform(-3.8, 3.8), resample=Image.Resampling.BILINEAR)
    scale = rng.choice((rng.uniform(10, 26), rng.uniform(19, 52))) / im.height
    im = im.resize((max(4, round(im.width * scale * rng.uniform(.87, 1.13))),
                    round(im.height * scale)),
                   rng.choice((Image.Resampling.BILINEAR, Image.Resampling.LANCZOS)))
    if rng.random() < .28:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.16, .60)))
    if rng.random() < .26:
        edge = rng.randrange(55, 155)
        im = im.point(lambda v: 255 if v > edge else 0)
    threshold = rng.randint(40, 135)
    box = im.point(lambda v: 255 if v > threshold else 0).getbbox()
    if box:
        glyph = np.array(im.crop(box))
        h, w = glyph.shape
        # Faint edge ink and white flecks from the neighbouring line.
        if min(h, w) >= 6 and rng.random() < .16:
            noise = np.random.default_rng(rng.getrandbits(32)).normal(0, 15, glyph.shape)
            glyph = np.clip(glyph + noise, 0, 255).astype(np.uint8)
        # Small edge losses from a neighbouring ink mask or a tight crop.
        if min(h, w) >= 5 and rng.random() < .14:
            side = rng.randrange(4)
            loss = rng.uniform(.02, .16)
            gap = max(1, round((h if side < 2 else w)*loss))
            glyph = (glyph[gap:], glyph[:-gap], glyph[:, gap:], glyph[:, :-gap])[side]
        # Very thin cracks in the print often split a glyph into two islands.
        if min(h, w) >= 7 and rng.random() < .105:
            if rng.random() < .5:
                glyph[:, rng.randint(2, glyph.shape[1]-2)] = 0
            else:
                glyph[rng.randint(2, glyph.shape[0]-2)] = 0
        if glyph.any():
            return _engine.fit_glyph(glyph)


def samples(args):
    rng = random.Random(args.seed)
    books = checked(args.reviewed)
    scans = pieces(args.pieces)
    fonts = printed(args.fonts)
    print("Reviewed", sum(map(len, books.values())), "pieces", sum(map(len, scans.values())),
          "fonts", sum(map(len, fonts.values())), flush=True)
    data = []
    for i, label in enumerate(_print.LABELS):
        if not (fonts[label] or scans[label] or books[label]):
            raise ValueError(f"No training data for {label}")
        count = 2400 if label == _notation.OTHER else 640 if books[label] else 200
        for _ in range(count):
            u = rng.random()
            if books[label] and (u < .49 or not (scans[label] or fonts[label])):
                source = books[label]
            elif scans[label] and (u < (.68 if books[label] else .38) or not fonts[label]):
                source = scans[label]
            else:
                source = fonts[label]
            original = rng.choice(source)
            if source is books[label] and rng.random() < .095:
                # Preserve sharp instances at their original scan pitch.
                im = _engine.fit_glyph(np.asarray(original))
            else:
                im = degrade(original, rng)
            if im is not None:
                data.append((im, i))
    x = torch.from_numpy(np.stack([v for v, _ in data]))[:, None]
    y = torch.tensor([label for _, label in data])
    print("Samples", len(x), "classes", y.unique().numel(), flush=True)
    return x, y


class PrintNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in ((1, 20), (20, 40), (40, 64)):
            layers.extend([nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()])
            if b == 64:
                layers.extend([nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()])
            layers.append(nn.MaxPool2d(2))
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.classes = nn.Sequential(nn.Dropout(.18), nn.Linear(576, len(_print.LABELS)))

    def forward(self, ink):
        features = self.encoder(ink)
        scores = self.classes(features)
        if self.training:
            return scores
        return scores.softmax(dim=1), features


def export(model, example, output):
    torch.onnx.export(model.eval(), example, output, input_names=["ink"],
                      output_names=["scores", "features"], opset_version=17,
                      dynamic_axes={key: {0: "batch"} for key in ("ink", "scores", "features")})
    net = onnx.load(output)
    onnx.helper.set_model_props(net, {"labels": " ".join(_print.LABELS)})
    onnx.checker.check_model(net)
    onnx.save(net, output)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    x, y = samples(args)
    if args.save_training:
        args.save_training.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(args.save_training / "train-pixels.npz",
                            x=x.numpy(), y=y.numpy(), labels=_print.LABELS)
    model = PrintNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    for epoch in range(args.epochs):
        correct = 0
        for ids in torch.randperm(len(x)).split(192):
            ink = x[ids]
            scores = model(ink + .035*torch.randn_like(ink))
            loss = nn.functional.cross_entropy(scores, y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (scores.detach().argmax(1) == y[ids]).sum().item()
        schedule.step()
        print(epoch+1, round(correct/len(x), 4), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.save_training:
        torch.save({"model": model.state_dict(), "labels": list(_print.LABELS)},
                   args.save_training / "train.pt")
    export(model, x[:1], args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("pieces", type=Path, nargs="+")
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/mathjax"))
    parser.add_argument("--epochs", type=int, default=27)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=6493)
    parser.add_argument("--save-training", type=Path,
                        help="Directory for a private training checkpoint and replay samples")
    parser.add_argument("--output", type=Path, default=Path("src/fastimr/models/print.onnx"))
    train(parser.parse_args())
