"""Train a small independent glyph classifier for inline base and mark verification."""
import argparse
from pathlib import Path
import random
import string

import numpy as np
from PIL import Image, ImageFilter, ImageFont, ImageOps
import torch
from torch import nn
import onnx

from fastimr import _engine
from fastimr._alphabet import LABELS, STYLES


def render(font, c):
    pixels = font.getmask(c)
    if not any(pixels) or bytes(pixels) == bytes(font.getmask("\uffff")):
        return None
    image = Image.frombytes("L", pixels.size, bytes(pixels))
    return image.crop(image.getbbox())


def sources(root):
    fonts = {name: ImageFont.truetype(str(root / f"MathJax_{name}.otf"), 64) for name in (
        "Math-Italic", "Math-BoldItalic", "Main-Regular", "Main-Italic", "Main-Bold",
        "Fraktur-Regular", "Fraktur-Bold", "AMS-Regular", "Caligraphic-Regular",
        "Caligraphic-Bold", "Script-Regular")}
    families = {"mathfrak": ["Fraktur-Regular", "Fraktur-Bold"], "mathbb": ["AMS-Regular"],
                "mathcal": ["Caligraphic-Regular", "Caligraphic-Bold", "Script-Regular"]}
    for index, label in enumerate(LABELS):
        if "{" in label:
            style, c = label[1:-1].split("{")
            assert c in STYLES[style]
            names = families[style]
        else:
            c = _engine.SYMBOLS[label[1:]] if label.startswith("\\") else label
            names = ["Math-Italic", "Math-BoldItalic", "Main-Regular", "Main-Italic", "Main-Bold"]
        images = [im for name in names if (im := render(fonts[name], c)) is not None]
        if images:
            yield index, images
        elif c in string.ascii_letters:
            raise ValueError(f"No font for {label}")


def distort(im, rng):
    im = ImageOps.expand(im, 5)
    change = rng.random()
    if change < .32:
        im = im.filter(ImageFilter.MaxFilter(3))
    elif change < .43:
        im = im.filter(ImageFilter.MinFilter(3))
    im = im.rotate(rng.uniform(-4, 4), resample=Image.Resampling.BILINEAR)
    scale = rng.uniform(14, 52) / im.height
    im = im.resize((max(4, round(im.width * scale * rng.uniform(.86, 1.14))),
                    round(im.height*scale)), Image.Resampling.BILINEAR)
    if rng.random() < .4:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .75)))
    if rng.random() < .45:
        cutoff = rng.randrange(65, 171)
        im = im.point(lambda v: 255 if v > cutoff else 0)
    box = im.point(lambda v: 255 if v > 65 else 0).getbbox()
    return _engine.fit_glyph(np.asarray(im.crop(box))) if box else None


def train(root, output):
    torch.manual_seed(745)
    torch.set_num_threads(3)
    rng = random.Random(745)
    samples = []
    for index, images in sources(root):
        for _ in range(96):
            pixels = distort(rng.choice(images), rng)
            if pixels is not None:
                samples.append((pixels, index))
    fit(samples, LABELS, output)


def fit(samples, labels, output):
    x = torch.from_numpy(np.stack([p for p, _ in samples]))[:, None]
    y = torch.tensor([label for _, label in samples])
    print("Glyphs", len(x), "classes", y.unique().numel(), flush=True)
    layers = []
    for a, b in [(1, 16), (16, 32), (32, 48)]:
        layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)])
    model = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.15), nn.Linear(432, len(labels)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 16)
    for epoch in range(16):
        correct = 0
        for ids in torch.randperm(len(x)).split(192):
            ink = x[ids]
            scores = model(ink + .045*torch.randn_like(ink))
            loss = nn.functional.cross_entropy(scores, y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (scores.detach().argmax(1) == y[ids]).sum().item()
        scheduler.step()
        print(epoch+1, round(correct/len(x), 4), flush=True)
    model = nn.Sequential(model, nn.Softmax(dim=1)).eval()
    torch.onnx.export(model, x[:1], output, input_names=["ink"], output_names=["scores"],
                      dynamic_axes={"ink": {0: "batch"}, "scores": {0: "batch"}}, opset_version=17)
    net = onnx.load(output)
    onnx.helper.set_model_props(net, {"labels": " ".join(labels)})
    onnx.checker.check_model(net)
    onnx.save(net, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/mathjax"))
    parser.add_argument("--output", type=Path, default=Path("src/fastimr/models/alphabet.onnx"))
    args = parser.parse_args()
    train(args.fonts, args.output)
