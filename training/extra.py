"""Generate additional one-line expressions with more font and spacing variation."""
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

from render import EXCLUDE, formula


@lru_cache(maxsize=256)
def font(name, size):
    return ImageFont.truetype(name, size, layout_engine=ImageFont.Layout.BASIC)


def draw_line(expr, rng, family):
    size = rng.randint(22, 42)
    small = round(size * rng.uniform(.60, .76))
    space = round(size * rng.uniform(0, .35))
    gap = rng.choice([0, 0, 1, 2])
    minus = rng.choice(["−", "−", "-"])
    image = Image.new("L", (1800, 100), 255)
    ink = ImageDraw.Draw(image)
    x = 10
    for part in re.findall(r"[_^]\{.\}|.", expr):
        char = part if len(part) == 1 else part[2]
        face = font(family, small if len(part) > 1 else size)
        shift = 0
        if part.startswith("^"):
            shift = -round(size * rng.uniform(.32, .45))
        if part.startswith("_"):
            shift = round(size * rng.uniform(.14, .26))
        if char == "-":
            char = minus
        padding = space if char in "=+-−<>≤≥≠×" else 0
        ink.text((x+padding, 56+shift), char, font=face, fill=0, anchor="ls")
        x += round(face.getlength(char)) + 2 * padding + gap
    return image.crop(ImageOps.invert(image).getbbox())


def generate(root):
    rng = random.Random(971)
    seen = set(EXCLUDE)
    for split in ("train", "dev", "test"):
        seen.update(json.loads((root / split / "labels.json").read_text()).values())
    for name, count in (("mixed", 4000), ("validation", 250), ("unseen", 250)):
        folder = root / name
        folder.mkdir(exist_ok=True)
        labels = {}
        while len(labels) < count:
            expr = formula(rng)
            if rng.random() < .25:
                expr = re.sub("[=<>≤≥≠]", rng.choice("+-"), expr)
            if expr in seen:
                continue
            seen.add(expr)
            family = rng.choice(["DejaVuSerif.ttf", "DejaVuSans.ttf", "LiberationSerif-Regular.ttf",
                                 "LiberationSans-Regular.ttf", "DejaVuSerif-Italic.ttf"])
            file = f"{len(labels):05}.png"
            draw_line(expr, rng, family).save(folder / file, compress_level=1)
            labels[file] = expr
        (folder / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
