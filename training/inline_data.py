"""Combine complete inline crops and compatible one-line pieces, never flattened displays."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import string

from PIL import Image

from corrections import fingerprint
from extra_chains import deepmath, latex_images
from fastimr import _scan, _scientific as sci
from render import typeset


SPELLINGS = {sci.latex([s]): i for i, s in enumerate(_scan.SYMBOLS) if i}
SPELLINGS.update({s: i for i, s in enumerate(_scan.SYMBOLS) if i})
PATTERN = re.compile("|".join(re.escape(s) + (r"(?![A-Za-z])" if re.fullmatch(r"\\[a-zA-Z]+", s) else "")
                              for s in sorted(SPELLINGS, key=len, reverse=True)))


def tokenize(text):
    text = text.strip().strip("$").replace("−", "-").replace("′", "'")
    text = re.sub(r"([_^])\s*\{\s*([a-zA-Z0-9])\s*\}", r"\1{\2}", text)
    text = re.sub(r"([_^])\s*([a-zA-Z0-9])", r"\1{\2}", text)
    ids = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        token = PATTERN.match(text, pos)
        if not token:
            return []
        ids.append(SPELLINGS[token.group()])
        pos = token.end()
    return ids


def read(path):
    return json.loads(path.read_text())


def gray(path):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", im.size, "white"), rgba).convert("L")


def folder_rows(folder, source):
    for name, text in read(folder / "labels.json").items():
        yield source, name, gray(folder / name), text


def book_rows(books):
    articles = {}
    for r in read(books / "previous/ibem.json"):
        article = r["article"]
        if articles.setdefault(article, r["split"]) != r["split"]:
            raise ValueError(f"Overlapping IBEM article {article}")
        if r["split"] == "train":
            yield "IBEM", r["image"], gray(books / "previous" / r["image"]), r["latex"]
    root = books / "round2/development"
    views = read(root / "views.json")["records"]
    for line in (root / "rules.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["id"]
        if views[key]["split"] == "train" and key.startswith(("reviewed-", "unimer-")):
            yield key.split("-")[0], key, gray(root / "images" / (key+".png")), r["math"]


def calls(rng, n):
    """Cover compact calls and scripts beyond the old expression alphabet."""
    def atom():
        return rng.choice(string.ascii_letters)

    def indexed():
        tag = rng.choice(string.ascii_letters + string.digits*2)
        return atom() + rng.choice("_^") + "{" + tag + "}"

    cases = {}
    while len(cases) < n:
        tag = indexed()
        choice = rng.randrange(6)
        if choice == 0:
            text = tag
        elif choice == 1:
            text = tag + rng.choice("+-=") + atom()
        elif choice == 2:
            text = atom() + "(" + tag + ")"
        else:
            func = (atom()+atom() if choice == 3 else tag if choice == 4 else atom())
            text = func + "(" + rng.choice(string.ascii_letters + string.digits) + ")"
        cases[text] = None
    return list(cases)


def extra_rows(parquet, out, rng):
    val = latex_images(parquet / "latex-val.parquet")
    excluded = {fingerprint(im) for _, im in val.values()}
    for text, (idx, im) in latex_images(parquet / "latex-train.parquet").items():
        if text not in val and fingerprint(im) not in excluded:
            yield "LaTeX-OCR", idx, im, text
    # deepmath() accepts only a restricted alphabet. No source LaTeX commands
    # are sent to the typesetter.
    questions = deepmath(parquet / "deepmath.parquet")
    terms = [t for t in questions if t not in val and 3 <= len(t) <= 23]
    rng.shuffle(terms)
    for name, texts in (("DeepMath", terms[:1300]), ("calls", calls(rng, 3600))):
        for i, dpi in enumerate((144, 216)):
            labels = {f"{j:05}.png": t for j, t in enumerate(texts) if j % 2 == i}
            folder = out / f"{name}-{dpi}"
            typeset(folder, labels, rng, dpi=dpi, rows=32)
            for path, text in labels.items():
                yield name, questions[text] if name == "DeepMath" else path, gray(folder / path), text


def rows(args, split, rng):
    pool = args.pieces
    articles = {}
    for item in read(pool / "pieces.json"):
        article = item["source"].split("/")[0]
        if articles.setdefault(article, item["split"]) != item["split"]:
            raise ValueError(f"Overlapping article {article}")
        if item["split"] == split and len(item["text"]) > 1:
            yield "GTDB", item["source"], gray(pool / item["image"]), item["text"]
    yield from folder_rows(args.layouts / split / "leaves", "layouts")
    yield from folder_rows(args.layouts / ("im2-"+split), "IM2LATEX")
    if split == "dev":
        return
    yield from folder_rows(args.layouts / "verified", "teacher")
    yield from book_rows(args.books)
    for name in ("train", "latex", "deepmath", "fonts"):
        yield from folder_rows(args.chains / name, "chains-"+name)
    yield from extra_rows(args.parquet, args.output, rng)


def reserve_images(folders):
    """Exclude identical rendered controls even when a random label coincides."""
    return {fingerprint(gray(path)) for root in folders for path in root.glob("*.png")}


def build(args):
    rng = random.Random(762)
    seen = reserve_images(args.reserve)
    for split in ("dev", "train"):
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        targets, sources = {}, {}
        counts = Counter()
        for source, key, im, text in rows(args, split, rng):
            ids = tokenize(text)
            if not ids or len(ids) > 96:
                continue
            if len(ids) == 1 and (not text.isalnum() or split == "dev"):
                continue
            if len(ids) == 1 and counts[source+"-single"] >= 500:
                continue
            digest = fingerprint(im)
            if digest in seen:
                continue
            x = sci.prepare(im, 20)
            steps = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if x is None or x.shape[-1]//4 < steps or sci.prepare(im, 28).shape[-1] > 640:
                continue
            seen.add(digest)
            name = f"{len(targets):05}.png"
            im.save(folder / name, compress_level=1)
            targets[name] = ids
            sources[name] = [source, key, text]
            counts[source + ("-single" if len(ids) == 1 else "")] += 1
        (folder / "targets.json").write_text(json.dumps(targets))
        (folder / "sources.json").write_text(json.dumps(sources))
        print(split, len(targets), counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pieces", "layouts", "chains", "parquet", "books", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reserve", type=Path, action="append", default=[],
                        help="Folder of held-out PNG crops to exclude by image hash")
    build(parser.parse_args())
