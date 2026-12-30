"""Add typography and ink variation to improve recognition across source articles."""
import json
from pathlib import Path
import random
import string
import sys

from PIL import Image, ImageFilter

from extra import draw_line


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    rng = random.Random(490)
    labels = {}

    def letter():
        return rng.choice(string.ascii_letters + "xyabntpqz" + string.digits)

    def atom():
        a = letter()
        return rng.choice([a, a, a + letter(), a + "(" + letter() + ")",
                           a + "^{" + rng.choice("123in") + "}",
                           a + "_{" + rng.choice("0123ijkmn") + "}"])

    def side():
        return atom() + "".join(rng.choice("+-") + atom() for _ in range(rng.randint(2, 5)))

    while len(labels) < 1400:
        label = side() + "=" + side()
        font = rng.choice(["DejaVuSerif.ttf", "LiberationSerif-Regular.ttf",
                           "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf",
                           "DejaVuSerif-Italic.ttf", "LiberationSerif-Italic.ttf"])
        image = draw_line(label, rng, font)
        if image.width > 1720 or image.height < 18:
            continue
        if rng.random() < .4:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.25, .6)))
        scale = rng.uniform(.72, 1.15)
        image = image.resize((round(image.width*scale), image.height), Image.Resampling.LANCZOS)
        name = f"{len(labels):05}.png"
        image.save(folder / name, compress_level=1)
        labels[name] = label
    (folder / "labels.json").write_text(json.dumps(labels, indent=2))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
