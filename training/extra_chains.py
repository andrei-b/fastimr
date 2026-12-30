"""Use supported DeepMath questions and LaTeX-OCR transcriptions for OCR, excluding solutions."""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
import re

from PIL import Image, ImageOps

from render import COMMANDS, typeset


def parse(text):
    """Whitelist the line vocabulary. Never feed source commands to TeX."""
    for token, name in COMMANDS.items():
        text = re.sub(r"\\" + name + r"(?![A-Za-z])", token, text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"([_^])([0-9ijkmn])", r"\1{\2}", text)
    if not re.fullmatch(r"(?:[a-zA-Z0-9+()=<>×αβγδθλμπσφωΔΩ≤≥≠-]|[_^]\{[0-9ijkmn]\})+", text):
        return None
    if re.search(r"[A-Za-z]{4}|[=+×<>≤≥≠-]$|^[=+×<>≤≥≠_^]|[+×=<>(-][_^]|\}[_^]", text):
        return None
    depth = 0
    for c in text:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return None
    return text if not depth else None


def deepmath(path):
    import duckdb

    rows = duckdb.execute("SELECT question FROM read_parquet(?)", [str(path)]).fetchall()
    result = {}
    for idx, (question,) in enumerate(rows):
        for match in re.finditer(r"\\\((.*?)\\\)|\\\[(.*?)\\\]|\$([^$]+)\$", question, re.S):
            label = parse(next(s for s in match.groups() if s is not None))
            if label and 3 <= len(label) <= 68 and any(t in label for t in "+-×=<>≤≥≠^_"):
                result.setdefault(label, idx)
    return result


def latex_images(path):
    import duckdb

    result = {}
    cursor = duckdb.execute("SELECT text, image.bytes FROM read_parquet(?)", [str(path)])
    index = -1
    while batch := cursor.fetchmany(1024):
        for text, blob in batch:
            index += 1
            if len(text) > 400:
                continue
            label = parse(text)
            if not label or not 4 <= len(label) <= 64 or label in result:
                continue
            with Image.open(BytesIO(blob)) as source:
                im = ImageOps.autocontrast(source.convert("L"))
            box = im.point(lambda v: 255 if v < 190 else 0).getbbox()
            if box:
                im = im.crop(box)
                if 1.5 <= im.width/im.height <= 22:
                    result[label] = index, im
    return result


def chains(items, out, count, rng):
    from PIL import ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    labels, sources = {}, {}
    pool = list(items)
    for _ in range(count * 10):
        if len(labels) >= count:
            break
        terms = rng.sample(pool, rng.randint(2, 4))
        parts = []
        for term in terms:
            im = items[term][1]
            height = 32 if "^" in term or "_" in term else 27
            parts.append(im.resize((round(height*im.width/im.height), height), Image.Resampling.LANCZOS))
        width = sum(im.width for im in parts) + 35*(len(parts)-1)
        if not 520 <= width <= 1650:
            continue
        result = Image.new("L", (width, 34), 255)
        draw = ImageDraw.Draw(result)
        x = 0
        for im in parts:
            if x:
                for y in [13, 20]:
                    draw.line((x+7, y, x+27, y), fill=0, width=2)
                x += 35
            result.paste(im, (x, (34-im.height)//2))
            x += im.width
        name = f"{len(labels):05}.png"
        result.save(out / name, compress_level=1)
        labels[name] = "=".join(terms)
        sources[name] = [items[t][0] for t in terms]
    if len(labels) != count:
        raise ValueError("Too few compatible LaTeX-OCR images")
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    (out / "sources.json").write_text(json.dumps(sources))
    print(out.name, count, "rows used", len({i for s in sources.values() for i in s}), flush=True)


def generate(root, out):
    rng = random.Random(631)
    validation = latex_images(root / "latex-val.parquet")
    training = latex_images(root / "latex-train.parquet")
    blocked = set(validation)
    validation_images = {hashlib.sha256(im.tobytes()).digest() for _, im in validation.values()}
    training = {k: (idx, im) for k, (idx, im) in training.items()
                if k not in blocked and hashlib.sha256(im.tobytes()).digest() not in validation_images}
    print("compatible labels", len(training), len(validation), flush=True)
    chains(training, out / "latex", 480, rng)
    chains(validation, out / "latex-test", 120, rng)
    questions = deepmath(root / "deepmath.parquet")
    terms = [t for t in questions if t not in blocked and 6 <= len(t) <= 32]
    labels, sources = {}, {}
    for i in range(500):
        name = f"{i:05}.png"
        parts = rng.sample(terms, rng.randint(2, 4))
        labels[name] = "=".join(parts)
        sources[name] = [questions[t] for t in parts]
    target = out / "deepmath"
    typeset(target, labels, rng, page_width=1350, rows=16)
    (target / "sources.json").write_text(json.dumps(sources))
    print("DeepMath", len(labels), "questions", len({i for s in sources.values() for i in s}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.parquet, args.output)
