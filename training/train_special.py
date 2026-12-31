"""Train the special-symbol CNN from scanned equations, glyphs and print controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch
from PIL import Image, ImageFont, ImageOps

from fastimr._special import LABELS, SPECIAL
from train_alphabet import distort, fit, render


def examples(terms, signs, compositions):
    pool = defaultdict(list)
    articles = set()
    for folder in (terms, signs):
        for rec in json.loads((folder / "pieces.json").read_text()):
            if rec["split"] != "train":
                continue
            articles.add(rec["source"].split("/")[0])
            c = rec["text"] if len(rec["text"]) == 1 else "?"
            if c in LABELS:
                with Image.open(folder / rec["image"]) as im:
                    pool[c].append(ImageOps.invert(im.convert("L")))
    folder = compositions / "train"
    for name, rec in json.loads((folder / "layouts.json").read_text()).items():
        if any(s.split("/")[0] not in articles | {"TeX"} for s in rec["sources"]):
            raise ValueError(f"Unknown training article in {name}")
        with Image.open(folder / name) as im:
            for op in rec["operators"]:
                crop = ImageOps.invert(im.crop(op["box"]))
                # Do not let white-paper noise define the training box.
                crop = crop.point(lambda v: v if v > 45 else 0)
                if crop.getbbox():
                    pool[op["label"]].append(crop.crop(crop.getbbox()))
    return pool


def train(terms, signs, compositions, fonts, output):
    torch.manual_seed(917)
    torch.set_num_threads(3)
    rng = random.Random(917)
    pool = examples(terms, signs, compositions)
    faces = [ImageFont.truetype(str(fonts / f"MathJax_{name}.otf"), 64)
             for name in ("Main-Regular", "Main-Bold", "Main-Italic", "Math-Italic",
                          "Math-BoldItalic", "AMS-Regular", "Size1-Regular", "Size2-Regular")]
    samples = []
    for i, char in enumerate(LABELS):
        glyph = "−" if char == "-" else char
        controls = [im for font in faces if (im := render(font, glyph)) is not None]
        if not (controls or pool[char]):
            raise ValueError(f"No sources for {char}")
        count = 1800 if char == "?" else 192 if char in SPECIAL else 112
        for _ in range(count):
            scans = pool[char]
            if scans and (not controls or rng.random() < (.95 if char == "?" else .48)):
                im = rng.choice(scans)
            else:
                im = rng.choice(controls)
            image = distort(im, rng)
            if image is not None:
                samples.append((image, i))
    fit(samples, LABELS, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("terms", "signs", "compositions"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/mathjax"))
    parser.add_argument("--output", type=Path, default=Path("src/fastimr/models/special.onnx"))
    args = parser.parse_args()
    train(args.terms, args.signs, args.compositions, args.fonts, args.output)
