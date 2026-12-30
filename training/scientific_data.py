"""Render disjoint shards of TeX equations with reproducible printing defects."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter

from fastimr import _scientific as s
from render import typeset


def formula(r):
    def atom():
        x = r.choice("ABCDEFGHIKLMNOPQRSTUVWXYZUVxyzabcdefghijkmnpqrstuvwαβγδθλμπσφωΔΩ")
        p = r.random()
        if p < .17:
            return [r.choice(s.CALLIGRAPHIC)]
        if p < .31:
            return [r.choice(s.GREEK)]
        if p < .36:
            return [r.choice(("0", "1", "2", "3", r"\infty", r"\partial", r"\nabla"))]
        if p < .51:
            return [x, r.choice(s.PRIMES)]
        if p < .70:
            return [x, r.choice(s.INDICES)]
        if p < .78:
            return [x, r.choice(["^{2}", "^{n}", "_{i}", "_{1}"])]
        return [x]

    def product():
        op = r.choice(s.BINARY + ("+", "-", "×", r"\wedge", r"\ltimes"))
        return atom() + [op] + (["_{c}"] if op == "×" and r.random() < .55 else []) + atom()

    def term():
        p = r.random()
        if p < .32:
            return atom()
        if p < .59:
            return product()
        if p < .76:
            return atom() + ["("] + atom() + [","] + atom() + [")"]
        if p < .90:
            return ["("] + product() + [")", r.choice(s.BINARY)] + atom()
        return [r.choice("TF")] + atom() + ["["] + product() + ["]"]

    rel = r.choice(s.RELATIONS + ("=", "=", r"\cong", r"\longrightarrow", "≤", "≥", "≠"))
    if r.random() < .18:
        rel = r.choice(s.ARROWS)
    body = term() + [rel] + term()
    if r.random() < .14:
        body += [r.choice(s.RELATIONS)] + term()
    if r.random() < .12:
        body.append(r.choice(",."))
    return body


def degrade(im, rng):
    """Combine low resolution, rotation, faded ink, noise and broken strokes."""
    if rng.random() < .18:
        return im
    if rng.random() < .42:
        im = im.rotate(rng.uniform(-.85, .85), expand=True, fillcolor=255,
                       resample=Image.Resampling.BICUBIC)
    if rng.random() < .55:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .62)))
    a = np.asarray(im, dtype=np.float32)
    if rng.random() < .38:
        a += (255-a)*rng.uniform(.08, .42)
    noise = np.random.default_rng(rng.getrandbits(64))
    if rng.random() < .45:
        a += noise.normal(0, rng.uniform(2, 14), a.shape)
    if rng.random() < .30:
        a[noise.random(a.shape) < rng.uniform(.002, .025)] = 255
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


def generate(root, samples):
    seen = set()
    shards = [("dev", 500), ("test", 1000)]
    shards += [(f"train-{i:03}", min(samples-i*2000, 2000)) for i in range((samples+1999)//2000)]
    for i, (name, count) in enumerate(shards):
        folder = root / name
        rng = random.Random(5800+i)
        targets, labels = {}, {}
        while len(labels) < count:
            tokens = formula(rng)
            expr = s.latex(tokens)
            if expr in seen:
                continue
            seen.add(expr)
            key = f"{len(labels):04}.png"
            labels[key] = expr
            targets[key] = [s.INDEX[t] for t in tokens]
        dpi = (144, 216, 144, 216, 288)[i % 5]
        packages = ("amssymb",) + (("lmodern",) if i % 3 == 1 else ())
        typeset(folder, labels, rng, dpi=dpi, packages=packages, amsmath=True,
                styles=("", "", "", r"\small ", r"\boldmath ", r"\large "))
        for key in labels:
            path = folder / key
            with Image.open(path) as im:
                crop = degrade(im, rng)
                if crop is not im:
                    crop.save(path, compress_level=1)
        (folder / "targets.json").write_text(json.dumps(targets))
        print(name, count, dpi, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=100000)
    args = parser.parse_args()
    generate(args.out, args.samples)
