"""Compose marked scan fragments, including hard negatives, and fit the inline mark CNN."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
import torch

from fastimr import _engine
from fastimr._marks import LABELS
from train_alphabet import render, fit
from nemotron_inline import patterns


def sources(terms, signs, teacher):
    verified = set()
    if teacher:
        rows = json.loads((teacher / "train/layouts.json").read_text())
        for line in (teacher / "teacher.jsonl").read_text().splitlines():
            item = json.loads(line)
            row = rows[item["image"]]
            if item["verified"] and item["target"] == row["text"]:
                verified.update(row["sources"])
    pool = defaultdict(list)
    trusted = []
    for folder in (terms, signs):
        for row in json.loads((folder / "pieces.json").read_text()):
            label = row["text"]
            if row["split"] != "train" or len(label) != 1 or not (label.isalnum() or label == "∗"):
                continue
            with Image.open(folder / row["image"]) as image:
                ink = ImageOps.invert(image.convert("L"))
            box = ink.point(lambda v: 255 if v > 65 else 0).getbbox()
            if box:
                pool[label].append(ink.crop(box))
                if row["source"] in verified and label.isalpha():
                    trusted.append(ink.crop(box))
    print("Teacher-confirmed layout sources", len(trusted), flush=True)
    return pool, trusted


def resize(im, height, aspect=1):
    return im.resize((max(1, round(height*aspect*im.width/im.height)), height), Image.Resampling.BILINEAR)


def compose(base, mark, kind, rng, role=None):
    """Paste the small glyph on the same scan before blur and quantization."""
    base = resize(base, 48, rng.uniform(.86, 1.14))
    if kind in ("hat", "tilde", "bar"):
        w = max(11, round(base.width*rng.uniform(.52, 1.12)))
        mark = mark.resize((w, rng.randint(2, 5) if kind == "bar" else rng.randint(6, 14)))
        x, y = (base.width-w)//2 + rng.randint(-1, 6), -mark.height-rng.randint(3, 10)
    else:
        height = rng.randint(15, 29) if kind == "prime" else rng.randint(17, 33)
        if kind == "other":
            height = rng.randint(19, 40)
        mark = resize(mark, height, rng.uniform(.8, 1.24))
        x = base.width+rng.randint(-2, 13)
        y = rng.randint(-max(2, int(height*.95)), 4)
        if role == "_" or (kind == "other" and role is None and rng.random() < .28):
            y = rng.randint(26, 43)
    origin = max(0, -x)+4, max(0, -y)+4
    im = Image.new("L", (max(base.width, x+mark.width)+origin[0]+4,
                         max(48, y+mark.height)+origin[1]+4))
    im.paste(base, origin)
    overlay = Image.new("L", im.size)
    overlay.paste(mark, (origin[0]+x, origin[1]+y))
    im = ImageChops.lighter(im, overlay)
    im = im.rotate(rng.uniform(-3, 3), resample=Image.Resampling.BILINEAR)
    if rng.random() < .34:
        im = im.filter(ImageFilter.MaxFilter(3))
    if rng.random() < .18:
        pen = ImageDraw.Draw(im)
        u, v = rng.randrange(im.width), rng.randrange(im.height)
        pen.line((u, v, u+4, v+1), 0, width=2)
    im = resize(im, rng.randint(14, 51))
    if rng.random() < .58:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .84)))
    if rng.random() < .46:
        cut = rng.randint(60, 148)
        im = im.point(lambda v: 255 if v >= cut else 0)
    im = ImageOps.autocontrast(im)
    box = im.point(lambda v: 255 if v > 70 else 0).getbbox()
    return im.crop(box) if box else None


def train(args):
    torch.manual_seed(6127)
    torch.set_num_threads(2)
    rng = random.Random(6127)
    pool, trusted = sources(args.terms, args.signs, args.teacher)
    bases = [im for c, images in pool.items() if c.isalpha() for im in images]
    controls = list(pool.keys())
    font = ImageFont.truetype(str(args.fonts / "MathJax_Main-Regular.otf"), 64)
    marks = {"prime": [render(font, "′")], "star": pool["∗"] + [render(font, "∗")],
             "bar": [Image.new("L", (32, 3), 255)], "hat": [render(font, "^")],
             "tilde": [render(font, "∼")]}
    for dx in (5, 9, 14, 21, 28):
        for weight in (5, 10, 14):
            im = Image.new("L", (dx+weight, 32))
            ImageDraw.Draw(im).polygon([(0, 31), (dx, 1), (dx+weight-1, 0), (weight//3, 31)], 255)
            marks["prime"].append(im)
    samples = []
    for i, label in enumerate(LABELS):
        for n in range(5000 if label == "other" else 2200):
            base = rng.choice(trusted if trusted and n % 4 == 0 else bases)
            if label == "other":
                char = rng.choice(controls)
                if char == "∗":
                    continue
                mark = rng.choice(pool[char])
            else:
                mark = rng.choice(marks[label])
            image = compose(base, mark, label, rng)
            if image is not None:
                samples.append((_engine.fit_glyph(np.asarray(image)), i))
    if args.nemotron:
        # The source supplies the notation only. Compose it from labeled
        # training ink, never assign a page's transcript to a random crop.
        pairs = patterns(args.nemotron)
        rng.shuffle(pairs)
        count = 0
        for char, role, index in pairs[:256]:
            if not all(pool[c] for c in char+index):
                continue
            for _ in range(16):
                pieces = [resize(rng.choice(pool[c]), 30) for c in index]
                mark = Image.new("L", (sum(p.width for p in pieces)+2*(len(pieces)-1), 30))
                x = 0
                for piece in pieces:
                    mark.paste(piece, (x, 0))
                    x += piece.width+2
                image = compose(rng.choice(pool[char]), mark, "other", rng, role)
                if image is not None:
                    samples.append((_engine.fit_glyph(np.asarray(image)), LABELS.index("other")))
                    count += 1
        print("NVIDIA script patterns", len(pairs), "new controls", count, flush=True)
    fit(samples, LABELS, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("terms", "signs"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--nemotron", type=Path, help="Local NVIDIA ocr_6.jsonl for ordinary index controls")
    parser.add_argument("--teacher", type=Path, help="Cached Jetson training layouts and teacher.jsonl")
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/mathjax"))
    parser.add_argument("--output", type=Path, default=Path("src/fastimr/models/marks.onnx"))
    train(parser.parse_args())
