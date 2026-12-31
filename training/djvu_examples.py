"""Make local training crops from scanned DjVu ink and separate paper layers."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import random
import re
import subprocess

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from fastimr import InlineVerifier, _engine


WORD = re.compile(r'\(word (\d+) (\d+) (\d+) (\d+) "([A-Za-z0-9()]{1,14})"\)')


def render(book, page, mode):
    data = subprocess.check_output(["ddjvu", "-format=pgm", f"-page={page}",
                                    f"-mode={mode}", str(book.resolve()), "-"], timeout=45)
    with Image.open(BytesIO(data)) as image:
        return image.convert("L")


def segments(mask, text):
    # The DjVu text layer has word boxes, in bottom-up source coordinates.
    for match in WORD.finditer(text):
        left, bottom, right, top = map(int, match.groups()[:4])
        word = match[5]
        if not (0 <= left < right <= mask.width and 0 <= bottom < top <= mask.height
                and 12 <= top - bottom <= 160 and right - left <= 1400):
            continue
        y = mask.height - top
        crop = mask.crop((left, y, right, mask.height - bottom))
        cols = np.asarray(crop).max(axis=0) > 100
        edges = np.flatnonzero(np.diff(np.pad(cols, 1)))
        if len(edges) != 2 * len(word):
            continue
        boxes = []
        for label, (a, b) in zip(word, edges.reshape(-1, 2), strict=True):
            part = crop.crop((a, 0, b, crop.height))
            x0, y0, x1, y1 = part.getbbox()
            w, h = x1 - x0, y1 - y0
            if h < max(11, .42 * crop.height) or w < 3 or w > 1.65 * h:
                break
            ink = part.crop((x0, y0, x1, y1))
            if label in "()":
                # Only keep a narrow arc that opens in the labeled direction.
                rows, xs = np.nonzero(np.asarray(ink) > 100)
                middle = xs[(rows >= .35*h) & (rows <= .65*h)]
                ends = xs[(rows < .18*h) | (rows > .82*h)]
                if (w > .55*h or not len(middle) or not len(ends) or
                        (ends.mean() - middle.mean()) * (1 if label == "(" else -1) < .20*w):
                    break
            box = [int(left+a+x0), y+y0, w, h]
            boxes.append((label, ink, box))
        else:
            yield from boxes


def verified(book, page, verifier, rng):
    text = subprocess.check_output(["djvutxt", f"--page={page}", "--detail=word",
                                    str(book.resolve())], timeout=30, text=True)
    mask = ImageOps.invert(render(book, page, "mask"))
    candidates = list(segments(mask, text))
    rng.shuffle(candidates)
    counts = Counter()
    batch = []
    for label, ink, box in candidates:
        if counts[label] >= 24:
            continue
        counts[label] += 1
        if label in "()":
            yield label, ink, box, None
        else:
            batch.append((label, ink, box))
    # OCR labels are weak supervision. Require separate visual agreement.
    if batch:
        inputs = [(box, _engine.fit_glyph(np.asarray(ink))) for _, ink, box in batch]
        for (label, ink, box), (guess, score) in zip(batch, verifier._classify(inputs), strict=True):
            if guess == label and score >= .8:
                yield label, ink, box, round(score, 4)


def patches(image, rng, count=6):
    # Reject blank bitonal backgrounds, edge shadows and residual text.
    w, h = 192, 96
    if image.width < w or image.height < h:
        return
    used = []
    for _ in range(150):
        x = rng.randint(0, image.width-w)
        y = rng.randint(0, image.height-h)
        if any(abs(x-u) < w and abs(y-v) < h for u, v in used):
            continue
        patch = image.crop((x, y, x+w, y+h))
        pixels = np.asarray(patch)
        if (pixels.min() < 118 or not 150 <= pixels.mean() <= 247 or
                not 1.25 <= pixels.std() <= 14 or int(pixels.max())-int(pixels.min()) > 60):
            continue
        used.append((x, y))
        yield patch, [x, y, w, h]
        if len(used) == count:
            break


def collect(args):
    out = args.output
    if set(args.train_pages) & set(args.test_pages):
        raise ValueError("Use separate pages for training and evaluation")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("ink", "paper"):
        (out / name).mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    verifier = InlineVerifier()
    seen = set()
    records = []
    for split, pages in (("train", args.train_pages), ("test", args.test_pages)):
        counts = Counter()
        for kind, books in (("ink", args.ink), ("paper", args.paper)):
            for i, book in enumerate(books):
                source = f"{kind}{i}"
                for page in pages:
                    if kind == "ink":
                        samples = verified(book, page, verifier, rng)
                    else:
                        samples = (("", p, b, None) for p, b in patches(render(book, page, "background"), rng))
                    for label, image, box, score in samples:
                        key = source, label
                        if counts[key] >= 48:
                            continue
                        identity = (image.size, image.tobytes())
                        if identity in seen:
                            continue
                        seen.add(identity)
                        counts[key] += 1
                        name = f"{kind}/{len(records):06d}.png"
                        image.save(out / name)
                        records.append(dict(image=name, split=split, book=source, page=page,
                                            box=box, text=label, confidence=score))
                print(split, source, sum(n for (b, _), n in counts.items() if b == source),
                      ''.join(sorted(c for b, c in counts if b == source)), flush=True)
        if any(not any(k == f"ink{i}" and c.isalpha() for k, c in counts)
               for i in range(len(args.ink))):
            raise ValueError(f"Each ink book needs usable {split} letters. Check text layers and page ranges.")
        for kind in ("ink", "paper"):
            if not any(k.startswith(kind) for k, _ in counts):
                raise ValueError(f"No usable {kind} for {split}. Check the DjVu layers and pages.")
    (out / "sources.json").write_text(json.dumps(records))
    mapping = {f"{kind}{i}": book.name for kind, books in (("ink", args.ink), ("paper", args.paper))
               for i, book in enumerate(books)}
    (out / "books.json").write_text(json.dumps(mapping, indent=2))


def composite(ink, paper, rng, *, control=False):
    """Treat the scanned glyph as opacity so the page shows through its counters."""
    if ink.width > paper.width or ink.height > paper.height:
        raise ValueError("The paper patch is smaller than the training crop")
    x = rng.randint(0, paper.width-ink.width)
    y = rng.randint(0, paper.height-ink.height)
    sheet = paper.crop((x, y, x+ink.width, y+ink.height))
    black = Image.new("L", ink.size, rng.randint(4, 46))
    blur = ImageFilter.GaussianBlur(rng.uniform(.1, .53))
    result = Image.composite(black, sheet, ink).filter(blur)
    if control:
        return result, Image.composite(black, Image.new("L", ink.size, 255), ink).filter(blur)
    return result


def layout(items, role, height):
    """Lay out baseline letters, descenders, parentheses and one script level."""
    x = 0
    parts = []
    for pos, (label, glyph) in enumerate(items):
        small = bool(pos and role)
        em = height * (.62 if small else 1)
        baseline = height * (.25 if role == "_" else -.57) if small else 0
        if label in "()":
            ratio, drop = 1.32, .24
        elif label in "gjpqy":
            ratio, drop = (1.24 if label == "j" else .93), .25
        elif label in "acemnorsuvwxz":
            ratio, drop = .68, 0
        else:
            ratio, drop = 1., 0
        h = max(5, round(ratio*em))
        w = max(2, round(glyph.width*h/glyph.height))
        scaled = glyph.resize((w, h), Image.Resampling.LANCZOS)
        parts.append((x, round(baseline+drop*em)-h, scaled))
        x += w + max(1, round(.075*em))
    top = min(y for _, y, _ in parts)
    bottom = max(y+im.height for _, y, im in parts)
    margin = max(3, height//7)
    mask = Image.new("L", (x+2*margin, bottom-top+2*margin))
    boxes = []
    for x, y, im in parts:
        pos = x+margin, y-top+margin
        mask.paste(im, pos)
        boxes.append([*pos, im.width, im.height])
    return mask, boxes


def sample(pool, kind, rng):
    def pick(chars):
        options = [c for c in chars if c in pool]
        return rng.choice(options or list(sorted(c for c in pool if c.isalpha())))

    role = ""
    if kind == "glyph":
        text = rng.choice(sorted(c for c in pool if c.isalnum()))
        letters = text
    elif kind == "call":
        text = letters = pick("TTfgXZ") + "(" + pick("zzxxZL") + ")"
    else:
        role = rng.choice("_^")
        base = pick("ABEHLMNPQTZKgpqfxzy")
        index = pick("0011223iijjklmntxz")
        if kind == "double":
            index += pick("ij012n")
        letters = base + index
        text = base + role + "{" + index + "}"
    sources = [rng.choice(pool[c]) for c in letters]
    size = rng.randint(9, 36) if kind == "glyph" else rng.randint(14, 33)
    ink, boxes = layout([(c, im) for c, (_, im) in zip(letters, sources, strict=True)], role, size)
    return text, ink, boxes, [name for name, _ in sources]


def generate(root, count, seed):
    rng = random.Random(seed)
    sources = json.loads((root / "sources.json").read_text())
    rows = []
    for split in ("train", "test"):
        pools = defaultdict(lambda: defaultdict(list))
        paper = []
        for r in sources:
            if r["split"] != split:
                continue
            with Image.open(root / r["image"]) as im:
                item = (r["image"], im.convert("L"))
            if r["text"]:
                pools[r["book"]][r["text"]].append(item)
            else:
                paper.append(item)
        (root / split).mkdir(exist_ok=True)
        (root / "flat" / split).mkdir(parents=True, exist_ok=True)
        for book, pool in pools.items():
            n = count if split == "train" else max(1, count//5)
            if not any(c.isalpha() for c in pool):
                raise ValueError(f"No letters in {book}, {split}")
            for i in range(n):
                kind = ("glyph", "single", "double", "call", "glyph", "single")[i % 6]
                if kind == "call" and not ("(" in pool and ")" in pool):
                    kind = "single"
                text, ink, boxes, names = sample(pool, kind, rng)
                paper_id, patch = rng.choice(paper)
                result, flat = composite(ink, patch, rng, control=True)
                filename = f"{split}/{book}-{i:05d}.png"
                result.save(root / filename)
                flat.save(root / "flat" / filename)
                rows.append(dict(image=filename, text=text, split=split, kind=kind,
                                 book=book, ink=names, boxes=boxes, paper=paper_id))
    (root / "pieces.json").write_text(json.dumps(rows))
    print("Crops", Counter((r["split"], r["kind"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ink", nargs="+", type=Path, required=True)
    parser.add_argument("--paper", nargs="+", type=Path, required=True)
    parser.add_argument("--train-pages", nargs="+", type=int, default=list(range(31, 41)))
    parser.add_argument("--test-pages", nargs="+", type=int, default=list(range(51, 57)))
    parser.add_argument("--count", type=int, default=2400, help="Training crops per book")
    parser.add_argument("--seed", type=int, default=874)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    collect(args)
    generate(args.output, args.count, args.seed)
