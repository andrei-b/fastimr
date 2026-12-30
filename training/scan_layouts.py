"""Build nested displays from registered GTDB components and harvest aligned CTC targets."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter

from fastimr import _display
from render import typeset
from scan_chains import Piece, pages


def operators(root, output):
    codes = {"33F3": "sum", "0252": "sum", "33F0": "int", "33F2": "sqrt"}
    records = defaultdict(list)
    for scan in json.loads((root / "registration.json").read_text()):
        if scan.get("accepted"):
            records[scan["article"]].append(scan)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    with ZipFile(root / "GTDB-1.zip") as archive, TemporaryDirectory() as tmp:
        for article, scans in sorted(records.items()):
            if not re.fullmatch(r"[a-zA-Z0-9_]+", article):
                raise ValueError(f"Unexpected article ID {article}")
            annotations = pages(archive, article, codes.get)
            subprocess.run(["pdfimages", "-f", "2", str(root / (article + ".pdf")),
                            str(Path(tmp) / "page")], check=True)
            for s in scans:
                sx, sy, tx, ty = s["parameters"]
                boxes = [(i, box, kind) for line in annotations[s["sheet"]]
                         for i, box, kind, _, _ in line if kind]
                if not boxes:
                    continue
                with Image.open(Path(tmp) / f"page-{s['page']-1:03}.pbm") as page:
                    for i, (l, t, r, b), kind in boxes:
                        crop = page.crop((round(l*sx+tx)-9, round(t*sy+ty)-9,
                                          round(r*sx+tx)+9, round(b*sy+ty)+9))
                        marks = _display.components(np.asarray(crop.convert("L")) < 128)
                        if not marks:
                            continue
                        m = max(marks, key=lambda x: x.h)
                        if m.h < 55 or min(m.left, m.top, crop.width-m.right, crop.height-m.bottom) < 1:
                            continue
                        limits = {"int": (.17, .55), "sum": (.61, 1.3), "sqrt": (.65, 6)}
                        low, high = limits[kind]
                        if not low < m.w/m.h < high:
                            continue
                        pixels = np.full((m.h, m.w), 255, dtype=np.uint8)
                        for a, end, y in m.runs:
                            pixels[y-m.top, a-m.left:end-m.left] = 0
                        name = f"{len(manifest):03}.png"
                        Image.fromarray(pixels).save(output / name)
                        manifest.append(dict(image=name, text=kind, axis=m.h/2, split=s["split"],
                                             source=f"{article}/{s['page']}/{i}"))
    (output / "pieces.json").write_text(json.dumps(manifest))
    typeset(output, {"sum.png": r"\sum", "int.png": r"\int", "sqrt.png": r"\sqrt{\phantom{x}}"},
            random.Random(73), rows=8, dpi=432, styles=("",), math_styles=(r"\displaystyle ",))


def pool(folders, split):
    buckets = defaultdict(list)
    articles = {}
    for folder in folders:
        for row in json.loads((folder / "pieces.json").read_text()):
            article = row["source"].split("/")[0]
            if articles.setdefault(article, row["split"]) != row["split"]:
                raise ValueError(f"Overlapping article {article}")
            if row["split"] != split:
                continue
            with Image.open(folder / row["image"]) as image:
                piece = Piece(image.copy(), row["text"], row["axis"], row["source"])
            text = piece.text
            if text in ("+", "-", "=", "sum", "int", "sqrt"):
                buckets[text].append(piece)
            else:
                buckets["term" if len(text) > 1 else "single"].append(piece)
    for kind in ("int", "sqrt", "sum"):
        if not buckets[kind]:
            with Image.open(folders[-1] / (kind + ".png")) as image:
                buckets[kind].append(Piece(image.copy(), kind, image.height/2, "TeX/" + kind))
    return buckets


@dataclass
class Tile:
    image: Image.Image
    axis: int
    # Tuple entries denote exactly one CTC target, strings denote layout.
    tokens: list


def resize(image, w, h):
    return image.resize((w, h), Image.Resampling.LANCZOS)


def row(left, right, gap):
    top = max(left.axis, right.axis)
    bottom = max(t.image.height-t.axis for t in (left, right))
    out = Image.new("L", (left.image.width + gap + right.image.width, top + bottom), 255)
    out.paste(left.image, (0, top-left.axis))
    out.paste(right.image, (out.width-right.image.width, top-right.axis))
    return Tile(out, top, left.tokens + right.tokens)


class Composer:
    def __init__(self, buckets, rng):
        self.buckets = buckets
        self.rng = rng
        self.sources = []

    def pick(self, key):
        p = self.rng.choice(self.buckets[key])
        self.sources.append(p.source)
        return p

    def term(self, key=None):
        p = self.pick(key or self.rng.choice(("single", "term")))
        h = 41 if all(c in "acemnorsuvwxz" for c in p.text) else 55
        if key in ("+", "-", "="):
            ratio = 48 / p.image.width
        else:
            ratio = (68 if "{" in p.text or "(" in p.text else h) / p.image.height
        im = resize(p.image, max(1, round(p.image.width*ratio)), max(1, round(p.image.height*ratio)))
        return Tile(im, round(p.axis*ratio), [(p.text,)])

    def line(self, keys):
        tile = self.term(keys[0])
        for key in keys[1:]:
            tile = row(tile, self.term(key), self.rng.randint(9, 18))
        tile.tokens = [("".join(t[0] for t in tile.tokens),)]
        return tile

    def argument(self):
        if self.rng.random() < .46:
            return self.line([None, self.rng.choice("+-"), None])
        return self.term()

    def fraction(self, a, b):
        w = max(a.image.width, b.image.width) + self.rng.randint(16, 36)
        gap = self.rng.randint(14, 25)
        rule = resize(self.pick("-").image, w, self.rng.randint(3, 5))
        out = Image.new("L", (w, a.image.height + b.image.height + 2*gap + rule.height), 255)
        out.paste(a.image, ((w-a.image.width)//2, 0))
        out.paste(rule, (0, a.image.height+gap))
        out.paste(b.image, ((w-b.image.width)//2, out.height-b.image.height))
        return Tile(out, a.image.height+gap+rule.height//2,
                    [r"\frac", "{", *a.tokens, "}", "{", *b.tokens, "}"])

    def radical(self, a):
        h = a.image.height + 30
        w = round(.62*h) + a.image.width + 12
        hook = self.pick("sqrt").image
        # Extend only the horizontal part of the rule.
        cut = min(hook.width-2, round(.87*hook.height))
        out = Image.new("L", (w, h), 255)
        x = round(.82*h)
        out.paste(resize(hook.crop((0, 0, cut, hook.height)), x, h))
        out.paste(resize(hook.crop((cut, 0, hook.width, hook.height)), w-x, h), (x, 0))
        out.paste(a.image, (w-a.image.width-7, 19))
        return Tile(out, a.axis+19, [r"\sqrt", "{", *a.tokens, "}"])

    def large(self, kind, body):
        sign = self.pick(kind).image
        equation = kind == "sum" and self.rng.random() < .65
        lower = self.line(["single", "=", "single"]) if equation else self.term("single")
        upper = self.term("single")

        def limit(tile):
            w, h = tile.image.size
            return resize(tile.image, round(.64*w), round(.64*h))

        a, b = limit(upper), limit(lower)
        gap = self.rng.randint(8, 15)
        if kind == "sum":
            w = self.rng.randint(89, 106)
            h = round(1.05*w)
            width = max(w, a.width, b.width)
            out = Image.new("L", (width, h+a.height+b.height+2*gap), 255)
            out.paste(resize(sign, w, h), ((width-w)//2, a.height+gap))
            out.paste(a, ((width-a.width)//2, 0))
            out.paste(b, ((width-b.width)//2, out.height-b.height))
            axis = a.height+gap+h//2
        else:
            h = self.rng.randint(146, 174)
            w = round(self.rng.uniform(.31, .40)*h)
            out = Image.new("L", (w+gap+max(a.width, b.width), h+10), 255)
            out.paste(resize(sign, w, h), (0, 5))
            out.paste(a, (w+gap, 0))
            out.paste(b, (round(.65*w), out.height-b.height))
            axis = out.height//2
        op = Tile(out, axis, ["\\"+kind, "_", "{", *lower.tokens, "}", "^", "{", *upper.tokens, "}", " "])
        return row(op, body, self.rng.randint(18, 30))

    def compose(self, family):
        self.sources.clear()
        if family == "frac":
            tile = self.fraction(self.argument(), self.argument())
        elif family == "root":
            tile = self.radical(self.argument())
        elif family == "nested":
            tile = self.fraction(self.radical(self.argument()), self.argument())
        else:
            body = self.fraction(self.argument(), self.argument()) if family.endswith("-frac") else self.argument()
            tile = self.large(family.split("-")[0], body)
        if self.rng.random() < .48:
            tile = row(self.line([None, "="]), tile, self.rng.randint(18, 30))
        scale = self.rng.uniform(.34, .84)
        im = resize(tile.image, *(round(v*scale) for v in tile.image.size))
        if self.rng.random() < .4:
            im = im.filter(ImageFilter.GaussianBlur(self.rng.uniform(.2, .6)))
        return im, tile.tokens


def aligned(layout, expected):
    if layout is None or layout.is_matrix or len(layout.tokens) != len(expected):
        return []
    crops = []
    for token, target in zip(layout.tokens, expected, strict=True):
        if isinstance(target, str):
            if not isinstance(token, str) or token != target:
                return []
        elif isinstance(token, str):
            return []
        else:
            crops.append((token.ink, target[0]))
    return crops


FAMILIES = ("frac", "root", "nested", "sum", "int", "sum-frac", "int-frac")


def generate(buckets, out, count, seed):
    composer = Composer(buckets, random.Random(seed))
    leaves = out / "leaves"
    leaves.mkdir(parents=True, exist_ok=True)
    records, labels, seen = {}, {}, set()
    for _ in range(count * 10):
        if len(records) == count:
            break
        family = FAMILIES[len(records) % len(FAMILIES)]
        image, tokens = composer.compose(family)
        text = "".join(t if isinstance(t, str) else t[0] for t in tokens)
        if text in seen:
            continue
        seen.add(text)
        name = f"{len(records):05}.png"
        image.save(out / name, compress_level=1)
        crops = aligned(_display.prepare(image), tokens)
        records[name] = dict(text=text, family=family, aligned=bool(crops), sources=composer.sources.copy())
        for i, (crop, label) in enumerate(crops):
            key = f"{name[:-4]}-{i}.png"
            crop.save(leaves / key, compress_level=1)
            labels[key] = label
    if len(records) != count:
        raise ValueError("Insufficient distinct displays")
    (out / "layouts.json").write_text(json.dumps(records))
    (leaves / "labels.json").write_text(json.dumps(labels))
    print(out.name, len(records), "aligned", sum(r["aligned"] for r in records.values()),
          "leaves", len(labels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("pieces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    signs = args.output / "operators"
    operators(args.archive, signs)
    for i, (split, count) in enumerate((("train", 2800), ("dev", 420), ("test", 700))):
        generate(pool([args.pieces, signs], split), args.output / split, count, 1701+i)
