"""Combine registered, annotated GTDB formula crops into long equations."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from fastimr import _line


SIGNS = {"1C2B": "+", "1C2D": "-", "1D3D": "=", "1980": "(", "1981": ")"}


@dataclass
class Piece:
    image: Image.Image
    text: str
    axis: float
    source: str


def character(code):
    if re.fullmatch(r"(01|41)(3[0-9]|4[1-9A-F]|5[0-9A]|6[1-9A-F]|7[0-9A])", code):
        return chr(int(code[2:], 16))
    return SIGNS.get(code, "")


def pages(archive, article, decode=character):
    raw = archive.read(f"GTDB-1/{article}.csv").decode("ascii", errors="replace")
    result = {}
    line = None
    for row in csv.reader(raw.splitlines()):
        if not row:
            continue
        if row[0] == "Sheet":
            result[row[2]] = lines = []
            line = None
        elif row[0] == "Line":
            line = []
            lines.append(line)
        elif row[0] in ("Text", "Image"):
            line = None
        elif row[0] == "Chardata" and line is not None:
            number, l, t, r, b, math, link, parent = map(int, row[1:9])
            line.append((number, (l, t, r, b), decode(row[9]) if math else "", link, parent))
    return result


def spans(line):
    """Keep contiguous terms and their attached scripts, never a partial script."""
    for i, (number, _, text, link, _) in enumerate(line):
        if not text or link not in (-1, 0):
            continue
        if text in "+-=":
            yield i, i+1, text
            continue
        if not text.isalnum():
            continue
        if i+1 < len(line) and line[i+1][3] in (1, 2):
            _, _, index, role, parent = line[i+1]
            if (index and index in _line.SCRIPTS and parent == number
                    and (i+2 == len(line) or line[i+2][3] not in (1, 2))):
                yield i, i+2, text + ("_" if role == 2 else "^") + "{" + index + "}"
            continue
        yield i, i+1, text
        for n in (2, 3, 4):
            chunk = line[i:i+n]
            if len(chunk) < n or any(not v[2] or v[3] != 0 for v in chunk[1:]):
                break
            if i+n < len(line) and line[i+n][3] in (1, 2):
                continue
            expr = "".join(v[2] for v in chunk)
            if re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9]|[+-][a-zA-Z0-9]|\([a-zA-Z0-9]\))", expr):
                yield i, i+n, expr


def page_pieces(image, scan, lines):
    import cv2

    sx, sy, tx, ty = scan["parameters"]
    for line in lines:
        for i, stop, text in spans(line):
            marks = line[i:stop]
            x, y, right, bottom = zip(*(m[1] for m in marks))
            h = bottom[0]-y[0]
            if h < 1 or any(b-a > h*.75 or b < a-.25*h for a,b in zip(right, x[1:])):
                continue
            box = (round(min(x)*sx+tx), round(min(y)*sy+ty),
                   round(max(right)*sx+tx), round(max(bottom)*sy+ty))
            l,t,r,b = box
            if l < 0 or t < 0 or r > image.width or b > image.height or r-l < 5 or b-t < 2:
                continue
            if text not in "+-=" and not 24 <= h*sy <= 95:
                continue
            # Registration can miss the ends of characters by a few pixels.
            # Recover connected strokes, excluding neighbouring letters.
            pad = 12
            crop = image.crop((l-pad, t-pad, r+pad, b+pad)).convert("L")
            mask = (np.asarray(crop) < 128).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            counts = np.bincount(labels[pad:-pad, pad:-pad].ravel(), minlength=n)
            keep = (counts >= stats[:, 4]*.55) & (stats[:, 4] >= 5)
            keep[0] = False
            if not keep.any() or counts[1:][~keep[1:]].sum() > 25:
                continue
            crop = Image.fromarray(keep[labels].astype(np.uint8)*255)
            bounds = crop.getbbox()
            a,c,e,f = bounds
            if (min(a,c,crop.width-e,crop.height-f) < 2 or
                    max(a,c,crop.width-e,crop.height-f) > pad+7):
                continue
            ink = ImageOps.invert(crop.crop(bounds))
            c -= pad
            w, height = ink.size
            if text == "-" and not (w >= 4*height and 22 <= w <= 95):
                continue
            if text == "=" and not (1.3 <= w/height <= 4.5 and 22 <= w <= 95):
                continue
            if text == "+" and not (.75 <= w/height <= 1.3 and 22 <= w <= 95):
                continue
            if text in "+-=":
                axis = height/2
            else:
                if not .12 < w/height < 5 or h < 32 or h > 82:
                    continue
                if "{" not in text and any(v[2].isalnum() and
                        (not .65*h <= v[1][3]-v[1][1] <= 1.65*h
                         or abs(v[1][3]-bottom[0]) > .52*h) for v in marks[1:]):
                    continue
                # Preserve the script's vertical offset from its base.
                base = text[0]
                level = .5 if base in "gjpqy" else (.46 if base in "acemnorsuvwxz" else .62)
                axis = (y[0]+level*h)*sy+ty-t-c
                if len(marks) == 2 and text[1] in "_^":
                    delta = (y[1]+bottom[1]-y[0]-bottom[0])/2
                    if (text[1] == "_" and delta < .18*h) or (text[1] == "^" and delta > -.18*h):
                        continue
            key = f"{scan['article']}/{scan['page']}/{marks[0][0]}-{marks[-1][0]}"
            yield Piece(ink, text, axis, key)


def extract(root, target, *, decode=character, crops=page_pieces):
    scans = json.loads((root / "registration.json").read_text())
    target.mkdir(parents=True, exist_ok=True)
    by_article = defaultdict(list)
    for scan in scans:
        if scan.get("accepted"):
            by_article[scan["article"]].append(scan)
    manifest = []
    hashes = set()
    with ZipFile(root / "GTDB-1.zip") as archive:
        for article, records in sorted(by_article.items()):
            if not re.fullmatch(r"[a-zA-Z0-9_]+", article):
                raise ValueError(f"Unexpected article ID {article}")
            if len({s["split"] for s in records}) != 1:
                raise ValueError(f"Overlapping article {article}")
            annotations = pages(archive, article, decode)
            with TemporaryDirectory() as tmp:
                subprocess.run(["pdfimages", "-f", "2", str(root / (article + ".pdf")),
                                str(Path(tmp) / "page")], check=True)
                for scan in records:
                    number = scan["page"]
                    path = Path(tmp) / f"page-{number-1:03}.pbm"
                    with Image.open(path) as image:
                        for piece in crops(image, scan, annotations[scan["sheet"]]):
                            digest = hashlib.sha256(piece.image.tobytes()).hexdigest()
                            if digest in hashes:
                                continue
                            hashes.add(digest)
                            name = f"{len(manifest):06}.png"
                            piece.image.save(target / name, compress_level=1)
                            manifest.append(dict(image=name, text=piece.text, axis=piece.axis,
                                                 source=piece.source, split=scan["split"]))
    (target / "pieces.json").write_text(json.dumps(manifest))


def combine(parts, rng):
    """Align the optical math axes, with one scan resolution per composite."""
    gap = rng.uniform(.14, .35)
    scale = rng.uniform(.38, .84)
    pieces = []
    for piece in parts:
        im = piece.image
        # Bring embedded math from different point sizes onto one scale.
        if piece.text in "+-=":
            ratio = 48 / im.width
        elif "{" in piece.text:
            ratio = 65 / im.height
        elif "(" in piece.text:
            ratio = 74 / im.height
        else:
            ratio = (42 if all(c in "acemnorsuvwxz+-" for c in piece.text) else 55) / im.height
        ratio = max(.75, min(1.6, ratio))
        size = tuple(max(1, round(v*ratio)) for v in im.size)
        y = round(piece.axis*ratio + rng.uniform(-1.5, 1.5))
        pieces.append((im.resize(size, Image.Resampling.LANCZOS), y))
    top = max(y for _, y in pieces)
    bottom = max(img.height-y for img, y in pieces)
    gaps = [rng.randint(round(40*gap), round(75*gap)) for _ in pieces[1:]]
    width = sum(img.width for img, _ in pieces)+sum(gaps)
    canvas = Image.new("L", (width, top+bottom), 255)
    x = 0
    for (img, y), pad in zip(pieces, gaps + [0], strict=True):
        canvas.paste(img, (x, top-y))
        x += img.width+pad
    size = tuple(round(v*scale) for v in canvas.size)
    result = canvas.resize(size, Image.Resampling.LANCZOS)
    if rng.random() < .4:
        result = result.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .6)))
    return result


def generate(pool, out, split, count, seed, *, inline=False):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    articles = {}
    for row in json.loads((pool / "pieces.json").read_text()):
        article = row["source"].split("/")[0]
        if articles.setdefault(article, row["split"]) != row["split"]:
            raise ValueError(f"Overlapping article {article}")
        if row["split"] != split:
            continue
        with Image.open(pool / row["image"]) as image:
            item = Piece(image.copy(), row["text"], row["axis"], row["source"])
        key = item.text if item.text in "+-=" else "simple" if len(item.text) == 1 else "term"
        buckets[key].append(item)
    if not all(buckets[key] for key in ("term", "simple", "=")) or not (buckets["+"] or buckets["-"]):
        raise ValueError(f"Insufficient scan pieces for {split}")
    out.mkdir(parents=True, exist_ok=True)
    labels, sources = {}, {}
    seen = set()
    for _ in range(count * 20):
        if len(labels) >= count:
            break
        terms = rng.randint(2, 4) if inline else rng.randint(7, 13)
        equal = rng.randint(1, terms-1) if inline else rng.randint(2, terms-2)
        pieces = []
        for i in range(terms):
            if i:
                op = "=" if i == equal else rng.choice("+-")
                pieces.append(rng.choice(buckets[op] or buckets["+"] or buckets["-"]))
            key = "term" if i in (0, equal) or rng.random() < .57 else "simple"
            pieces.append(rng.choice(buckets[key]))
        label = "".join(p.text for p in pieces)
        if label in seen:
            continue
        image = combine(pieces, rng)
        low, high = (3, 20) if inline else (16, 65)
        if not low <= image.width/image.height <= high:
            continue
        name = f"{len(labels):05}.png"
        image.save(out / name, compress_level=1)
        labels[name] = label
        sources[name] = [p.source for p in pieces]
        seen.add(label)
    if len(labels) != count:
        raise ValueError("Too few distinct equations")
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    (out / "sources.json").write_text(json.dumps(sources))
    print(split, count, "unique pieces", len({x for line in sources.values() for x in line}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Extracted GTDB reproduction directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pool = args.output / "pieces"
    extract(args.archive, pool)
    for split, count, seed in (("train", 2000, 1361), ("dev", 160, 1362), ("test", 300, 1363)):
        generate(pool, args.output / split, split, count, seed)
