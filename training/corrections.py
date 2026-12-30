"""Convert verified local YAGF corrections to a CTC shard without executing LaTeX."""
import argparse
import base64
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image

from fastimr import _scientific as sci


# Match a complete control word. An unknown command must not be interpreted
# as a known command followed by a run of ordinary letters.
SPELLINGS = {sci.latex([token]): i for i, token in enumerate(sci.SYMBOLS) if i}
SPELLINGS.update({t: i for i, t in enumerate(sci.SYMBOLS) if i})
SPELLINGS.update({char: sci.INDEX[command] for char, command in {
    "∧": r"\wedge", "∨": r"\vee", "≅": r"\cong", "⋉": r"\ltimes",
    "→": r"\rightarrow", "∈": r"\in", "≡": r"\equiv", "≈": r"\approx",
}.items()})
PATTERN = re.compile("|".join(re.escape(s) + (r"(?![A-Za-z])" if re.fullmatch(r"\\[a-zA-Z]+", s) else "")
                              for s in sorted(SPELLINGS, key=len, reverse=True)))


def tokenize(text):
    text = text.strip().replace("−", "-").replace("′", "'")
    for left, right in [(r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")]:
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    ids, pos = [], 0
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


def fingerprint(image):
    return hashlib.sha256(f"{image.width},{image.height}:".encode() + image.tobytes()).hexdigest()


def convert(source, out, reserved=None):
    excluded = set()
    if reserved:
        for case in json.loads(reserved.read_text())["cases"]:
            with Image.open(reserved.parent / case["image"]) as sample:
                excluded.add(fingerprint(sample.convert("L")))
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    stats, targets = Counter(), {}
    for path in sorted(source.glob("*.json")):
        row = json.loads(path.read_text())
        if row.get("format") != "fastimr-correction/1" or row.get("verified") is not True:
            stats["unverified"] += 1
            continue
        ids = tokenize(row["text"])
        if not ids:
            stats["unsupported"] += 1
            continue
        with Image.open(BytesIO(base64.b64decode(row["png_base64"], validate=True)), formats=["PNG"]) as im:
            gray = im.convert("L")
        key = fingerprint(gray)
        if key in excluded:
            stats["reserved"] += 1
            continue
        pixels = sci.prepare(gray)
        steps = len(ids) + sum(a == b for a,b in zip(ids,ids[1:]))
        if pixels is None or pixels.shape[-1] // 4 < steps:
            stats["unusable"] += 1
            continue
        name = key + ".png"
        if name in targets and targets[name] != ids:
            raise ValueError(f"Conflicting reviewed labels for {name}")
        gray.save(out / name)
        targets[name] = ids
    (out / "targets.json").write_text(json.dumps(targets))
    stats["accepted"] = len(targets)
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reserve", type=Path, help="YAGF benchmark manifest whose images must be excluded")
    args = parser.parse_args()
    print(convert(args.source, args.out, args.reserve))
