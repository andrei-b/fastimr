"""Harvest single-fraction arguments from the original IM2LATEX-100K PNGs."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter

from extra_chains import parse
from fastimr import _display, _line
from render import EXCLUDE


def arguments(text):
    if not text or text.count(r"\frac") != 1:
        return None
    rest = text.split(r"\frac", 1)[1].split()
    args = []
    for _ in range(2):
        if not rest or rest[0] != "{":
            return None
        depth = 0
        for i, t in enumerate(rest):
            depth += (t == "{") - (t == "}")
            if not depth:
                break
        if depth:
            return None
        args.append(parse(" ".join(rest[1:i])))
        rest = rest[i+1:]
    return args if any(args) else None


def extract(blob, args):
    with Image.open(BytesIO(blob)) as image:
        gray = image.convert("L")
    bounds = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not bounds:
        return
    pixels = np.asarray(gray.crop(bounds))
    marks = _display.components(pixels < 190)
    groups = [children for kind, children in _display.structures(marks) if kind == "frac"]
    if len(groups) != 1:
        return
    for marks, label in zip(groups[0], args, strict=True):
        if not label or label in EXCLUDE or _display.structures(marks):
            continue
        crop = _display.fragment(pixels, marks)
        if crop is None:
            continue
        im = crop.ink
        n = len(re.findall(r"[_^]\{.\}|.", label))
        if im.height >= 8 and .14*n < im.width/im.height < 1.65*n and n <= 24:
            yield im, label


def distort(image, rng):
    """Simulate uneven sampling, ink spread, skew, blur and noisy scan backgrounds."""
    w, h = image.size
    slope = rng.uniform(-.025, .025)
    shear = rng.uniform(-.12, .12)
    sx, sy = rng.uniform(.86, 1.15, 2)
    dx, dy = int(3 + abs(shear)*h), int(3 + abs(slope)*w)
    affine = (sx, shear, -dx, slope, sy, -dy)
    im = image.transform((int((w+2*dx)/sx), int((h+2*dy)/sy)), Image.Transform.AFFINE,
                         affine, Image.Resampling.BICUBIC, fillcolor=255)
    if rng.random() < .18:
        im = Image.blend(im, im.filter(ImageFilter.MinFilter(3)), rng.uniform(.16, .46))
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .66)))
    noise = rng.normal(0, rng.uniform(3, 11), (im.height, im.width))
    pixels = np.asarray(im) * rng.uniform(.88, 1.) + noise + rng.uniform(0, 9)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def build(path, output, limit, seed, excluded=()):
    import duckdb

    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    records, labels, used = {}, {}, set()
    cursor = duckdb.connect(config={"threads": 1}).execute(
        "SELECT formula_id, formula_normalized, image.bytes FROM read_parquet(?)", [str(path)])
    while len(records) < limit and (batch := cursor.fetchmany(256)):
        for idx, text, blob in batch:
            if len(records) >= limit:
                break
            if idx in excluded or idx in used or not (args := arguments(text)):
                continue
            for im, label in extract(blob, args):
                for _ in range(2):
                    sample = distort(im, rng)
                    if _line.prepare(sample) is None:
                        continue
                    name = f"{len(labels):06}.png"
                    sample.save(output / name, compress_level=1)
                    labels[name] = label
                    records[name] = idx
                    used.add(idx)
    print(output.name, len(used), "formulas", len(labels), "distorted fragments", flush=True)
    (output / "labels.json").write_text(json.dumps(labels))
    (output / "sources.json").write_text(json.dumps(records))
    return used


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("val", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    held = build(args.val, args.output / "im2-dev", 400, 1805)
    build(args.train, args.output / "im2-train", 3200, 1806, held)
