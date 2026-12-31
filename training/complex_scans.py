"""Assemble long equations with aligned symbol boxes from independent scanned articles."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter

from fastimr._special import BINARY, RELATION, tex
from scan_chains import Piece
from scan_layouts import Composer, Tile, pool, resize


def sources(terms, operators, signs, split):
    articles = {}
    groups = pool([terms, operators], split)
    for folder in (terms, operators, signs):
        for rec in json.loads((folder / "pieces.json").read_text()):
            article = rec["source"].split("/")[0]
            if articles.setdefault(article, rec["split"]) != rec["split"]:
                raise ValueError(f"Overlapping article {article}")
            if folder == signs and rec["split"] == split:
                with Image.open(folder / rec["image"]) as image:
                    groups[rec["text"]].append(Piece(image.convert("L"), rec["text"], rec["axis"], rec["source"]))
    return groups


def line_text(tile):
    return "".join(t if isinstance(t, str) else t[0] for t in tile.tokens)


class LongComposer(Composer):
    def operand(self, kind):
        if kind == "chain":
            return self.term()
        if kind == "nested":
            return self.fraction(self.radical(self.argument()), self.argument())
        if kind == "root":
            return self.radical(self.argument())
        frac = self.fraction(self.argument(), self.argument())
        return frac if kind == "frac" else self.large(kind, frac)

    def equation(self, family):
        rng = self.rng
        self.sources.clear()
        if family == "chain":
            kinds = [family] * rng.randint(6, 10)
        elif family == "fraction":
            kinds = [rng.choice(("frac", "root", "nested")) for _ in range(rng.randint(3, 5))]
        else:
            kinds = ["sum", "int", rng.choice(("nested", "frac", "root"))]
            rng.shuffle(kinds)
        binary = [s for s in BINARY if self.buckets.get(s)]
        relation = [s for s in RELATION if self.buckets.get(s)]
        if not binary or not relation:
            raise ValueError("Both scanned operators and relations are required")
        pivot = rng.randrange(1, len(kinds))
        tiles, targets = [], []
        for i, kind in enumerate(kinds):
            if i:
                op = rng.choice(relation if i == pivot else binary)
                source = self.pick(op)
                scale = rng.uniform(43, 53) / min(1.7*source.image.height, source.image.width)
                im = resize(source.image, *(max(1, round(d*scale)) for d in source.image.size))
                targets.append((len(tiles), op, source.source))
                tiles.append(Tile(im, im.height//2, [tex(op)]))
            tiles.append(self.operand(kind))
        top = max(t.axis for t in tiles)
        height = top + max(t.image.height-t.axis for t in tiles)
        offsets, width = [], 0
        for tile in tiles:
            if width:
                width += rng.randint(12, 27)
            offsets.append((width, top-tile.axis))
            width += tile.image.width
        line = Image.new("L", (width, height), 255)
        for t, pos in zip(tiles, offsets, strict=True):
            line.paste(t.image, pos)
        scale = rng.uniform(.38, .78)
        w, h = round(width*scale), round(height*scale)
        line = resize(line, w, h)
        if rng.random() < .55:
            line = line.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .66)))
        if rng.random() < .4:
            noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2, 10), (h, w))
            line = Image.fromarray((np.asarray(line) + noise).clip(0, 255).astype(np.uint8))
        boxes = []
        for index, op, source in targets:
            x, y = offsets[index]
            a, b = tiles[index].image.size
            box = [round(x*w/width), round(y*h/height), round((x+a)*w/width), round((y+b)*h/height)]
            boxes.append(dict(box=box, label=op, source=source))
        # Spaces after control words keep the following operand separate.
        text = "".join(line_text(t) + (" " if i % 2 else "") for i, t in enumerate(tiles)).strip()
        return line, dict(text=text, family=family, operators=boxes, sources=self.sources.copy())


def generate(terms, operators, signs, output, counts, seed=821):
    seen = set()
    for i, (split, count) in enumerate(zip(("train", "dev", "test"), counts, strict=True)):
        composer = LongComposer(sources(terms, operators, signs, split), random.Random(seed+i))
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        for _ in range(5*count):
            if len(records) == count:
                break
            im, record = composer.equation(("chain", "fraction", "calculus")[len(records) % 3])
            if record["text"] in seen:
                continue
            seen.add(record["text"])
            name = f"{len(records):05}.png"
            im.save(folder / name, compress_level=1)
            records[name] = record
        if len(records) != count:
            raise ValueError("Not enough distinct compositions")
        (folder / "layouts.json").write_text(json.dumps(records, ensure_ascii=False))
        print(split, count, sum(len(r["operators"]) for r in records.values()), "signs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("terms", "operators", "signs", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--counts", nargs=3, type=int, default=[1800, 180, 360])
    args = parser.parse_args()
    generate(args.terms, args.operators, args.signs, args.output, args.counts)
