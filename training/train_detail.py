"""Fit an independent low-resolution glyph classifier on training scans and printed type."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import string

import numpy as np
from PIL import Image, ImageFilter, ImageFont, ImageOps
import torch

from fastimr import _engine
from train_alphabet import render, fit

LABELS = string.ascii_letters + string.digits + "'*+-.,"
FONTS = ("Math-Italic", "Math-BoldItalic", "Main-Regular", "Main-Italic", "Main-Bold")


def sources(root):
    ordinary, scripts = defaultdict(list), defaultdict(list)
    for row in json.loads((root / "pieces.json").read_text()):
        if row["split"] != "train":
            continue
        label = row["text"]
        pair = re.fullmatch(r"[a-zA-Z][_^]\{([a-zA-Z0-9])\}", label)
        if not pair and (len(label) != 1 or label not in LABELS):
            continue
        with Image.open(root / row["image"]) as image:
            gray = image.convert("L")
            # A dark paper background can exceed the ink threshold.
            if row.get("paper"):
                gray = ImageOps.autocontrast(gray)
            ink = ImageOps.invert(gray)
        if pair:
            # Only take cleanly separated indices with exactly one gap.
            cols = np.asarray(ink).max(axis=0) > 85
            edges = np.flatnonzero(np.diff(np.pad(cols, 1)))
            if len(edges) != 4:
                continue
            ink = ink.crop((edges[2], 0, edges[3], ink.height))
        box = ink.point(lambda v: 255 if v > 65 else 0).getbbox()
        if box:
            if pair:
                scripts[pair[1]].append(ink.crop(box))
            else:
                ordinary[label].append(ink.crop(box))
    return ordinary, scripts


def small(im, rng):
    # Vary stroke width and grid phase before sampling. The decoder sees
    # a normalized enlargement of a glyph that may have only five rows.
    im = ImageOps.expand(im, tuple(rng.randint(4, 10) for _ in range(4)))
    if rng.random() < .32:
        im = im.filter(ImageFilter.MaxFilter(3))
    im = im.rotate(rng.uniform(-4, 4), resample=Image.Resampling.BILINEAR)
    scale = rng.choice((rng.uniform(6, 14), rng.uniform(11, 34))) / im.height
    im = im.resize((max(3, round(im.width * scale * rng.uniform(.86, 1.14))),
                    round(im.height*scale)), rng.choice((Image.Resampling.LANCZOS, Image.Resampling.BILINEAR)))
    if rng.random() < .25:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .55)))
    if rng.random() < .25:
        cutoff = rng.randrange(65, 145)
        im = im.point(lambda v: 255 if v > cutoff else 0)
    scale = rng.uniform(12, 27) / im.height
    im = im.resize((max(3, round(im.width*scale)), round(im.height*scale)), Image.Resampling.BILINEAR)
    threshold = rng.randint(55, 102)
    box = im.point(lambda v: 255 if v > threshold else 0).getbbox()
    if box and min(box[2]-box[0], box[3]-box[1]) >= 2:
        return _engine.fit_glyph(np.asarray(im.crop(box)))


def train(args):
    rng = random.Random(619)
    torch.manual_seed(619)
    torch.set_num_threads(2)
    fonts = [ImageFont.truetype(str(args.fonts / f"MathJax_{name}.otf"), 64) for name in FONTS]
    ordinary, scripts = sources(args.pool)
    print("Scans", sum(map(len, ordinary.values())), "indices", sum(map(len, scripts.values())), flush=True)
    samples = []
    for i, label in enumerate(LABELS):
        value = {"'": "′", "*": "∗", "-": "−"}.get(label, label)
        printed = [g for f in fonts if (g := render(f, value)) is not None]
        for _ in range(680 if label in "ilj1t0OoxzXZLk2n" else 260):
            source = rng.random()
            choices = (scripts[label] if scripts[label] and source < .28 else
                       ordinary[label] if ordinary[label] and source < .52 else printed)
            pixels = small(rng.choice(choices), rng)
            if pixels is not None:
                samples.append((pixels, i))
    fit(samples, LABELS, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/mathjax"))
    parser.add_argument("--output", type=Path, default=Path("src/fastimr/models/inline-detail.onnx"))
    train(parser.parse_args())
