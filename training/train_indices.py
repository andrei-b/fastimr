"""Train two character positions together, including detached marks and primes."""
import argparse
from pathlib import Path
import random
import string

import numpy as np
import onnx
from PIL import Image, ImageFilter, ImageFont, ImageOps
import torch
from torch import nn

from fastimr import _letters
from fastimr._indices import SYMBOLS, fit


def glyphs(root, name, chars):
    font = ImageFont.truetype(str(root / f"MathJax_{name}.otf"), 48)
    glyphs = {}
    for c in chars:
        value = {"'": "′", "*": "∗", "-": "−"}.get(c, c)
        mask, (_, y) = font.getmask2(value, anchor="ls")
        if not any(mask) or bytes(mask) == bytes(font.getmask("\uffff")):
            raise ValueError(f"{name} lacks {value}")
        im = Image.frombytes("L", mask.size, bytes(mask))
        box = im.getbbox()
        glyphs[c] = im.crop(box), y + box[1]
    return glyphs


def render(font, label, rng, *, mixed=False):
    im = Image.new("L", (144, 96))
    x = 10
    for ch in label:
        glyph, y = font[ch]
        im.paste(glyph, (x, y+56+rng.randint(-1, 1)))
        x += glyph.width + (rng.randint(-1, 13) if mixed else rng.randint(0, 7))
    im = ImageOps.expand(im.crop(im.getbbox()), 4)
    if rng.random() < .4:
        im = im.filter(ImageFilter.MaxFilter(3))
    im = im.rotate(rng.uniform(-4, 4), resample=Image.Resampling.BILINEAR)
    h = rng.randint(12, 38)
    w = max(5, round(im.width / im.height * h * rng.uniform(.87, 1.16)))
    im = im.resize((w, h), Image.Resampling.BILINEAR)
    if rng.random() < .35:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .65)))
    if rng.random() < .68:
        threshold = rng.randint(55, 155)
        im = im.point(lambda v: 255 if v > threshold else 0)
    box = im.point(lambda v: 255 if v > 65 else 0).getbbox()
    return fit(np.asarray(im.crop(box))) if box else None


def mixed_labels(rng):
    lower = "".join(c for c in _letters.GREEK if c.islower())
    common = string.ascii_lowercase*2 + "ijklmnpqrstuvabcde" * 3
    greek = lower + "αβγδθλμνπρστφϕχω" * 3
    letters = common + greek + string.ascii_uppercase + string.digits
    for _ in range(16000):
        yield rng.choice(_letters.SYMBOLS[1:])
    for _ in range(40000):
        pair = rng.choices(letters, k=2)
        if rng.random() < .08:
            pair[1] = pair[0]
        yield "".join(pair)


def original_labels(rng):
    pool = string.ascii_lowercase*4 + string.ascii_uppercase + string.digits
    for i in range(30000):
        if i < 12800:
            yield rng.choice(pool + "'*ijkmn"*3)
        elif i < 14500:
            yield "-" + rng.choice("1111123456789")
        else:
            yield rng.choice(pool) + rng.choice(pool)


def train(root, output, mixed=False):
    torch.manual_seed(130)
    torch.set_num_threads(3)
    rng = random.Random(130)
    digits = glyphs(root, "Main-Regular", string.digits + "'*-")
    fonts = [digits | glyphs(root, name, string.ascii_letters) for name in
             ("Math-Italic", "Math-BoldItalic", "Main-Italic", "Main-Regular")]
    symbols = _letters.SYMBOLS if mixed else SYMBOLS
    if mixed:
        greek = [glyphs(root, name, "".join(_letters.GREEK))
                 for name in ("Math-Italic", "Math-BoldItalic")]
        capitals = glyphs(root, "Main-Regular", "".join(c for c in _letters.GREEK if c.isupper()))
        fonts = [fonts[0] | greek[0] | capitals, fonts[0] | greek[0],
                 fonts[1] | greek[1], fonts[2] | greek[0], fonts[3] | greek[0] | capitals]
    samples = []
    for label in (mixed_labels(rng) if mixed else original_labels(rng)):
        pixels = render(rng.choice(fonts), label, rng, mixed=mixed)
        if pixels is not None:
            samples.append((pixels, [symbols.index(c) for c in label.ljust(2)]))
    x = torch.from_numpy(np.stack([p for p, _ in samples]))[:, None]
    y = torch.tensor([label for _, label in samples])
    print("Training crops", len(y), flush=True)
    layers = []
    for a, b in [(1, 16), (16, 32), (32, 64)]:
        layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)])
    model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(512, 256), nn.ReLU(),
                          nn.Dropout(.10), nn.Linear(256, len(symbols)*2), nn.Unflatten(1, (2, -1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 15)
    for epoch in range(15):
        correct = 0
        for ids in torch.randperm(len(x)).split(192):
            ink = x[ids]
            scores = model(ink + .04*torch.randn_like(ink))
            loss = nn.functional.cross_entropy(scores.flatten(0, 1), y[ids].flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (scores.detach().argmax(2) == y[ids]).all(1).sum().item()
        scheduler.step()
        print(epoch+1, round(correct/len(x), 4), flush=True)
    model = nn.Sequential(model, nn.Softmax(dim=2)).eval()
    torch.onnx.export(model, x[:1], output, input_names=["ink"], output_names=["scores"],
                      dynamic_axes={"ink": {0: "batch"}, "scores": {0: "batch"}}, opset_version=17)
    net = onnx.load(output)
    onnx.helper.set_model_props(net, {"symbols": symbols})
    onnx.checker.check_model(net)
    onnx.save(net, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/mathjax"))
    parser.add_argument("--greek", action="store_true", help="Train the mixed Greek and Latin reader")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "letters.onnx" if args.greek else "indices.onnx"
    train(args.fonts, args.output or Path("src/fastimr/models") / name, args.greek)
