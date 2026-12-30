"""Generate wide transcription tests from the held-out scan layouts."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def generate(folder, output, count):
    layouts = json.loads((folder / "layouts.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    # Keep the first 40 layouts separate for the short-crop comparison.
    source = iter((k, row["text"]) for k, row in list(layouts.items())[40:]
                  if "=" not in row["text"] and row["family"] in ("root", "frac", "nested"))
    rows = []
    for i in range(count):
        terms, labels, names = [], [], []
        while sum(im.width for im in terms) + 60*(len(terms)-1) <= 12*96:
            try:
                name, label = next(source)
            except StopIteration:
                raise ValueError(f"Only enough eligible layouts for {i} chains") from None
            with Image.open(folder / name) as image:
                size = round(image.width*96/image.height), 96
                terms.append(image.convert("L").resize(size, Image.Resampling.LANCZOS))
            labels.append(label)
            names.append(name)
        line = Image.new("L", (sum(t.width for t in terms) + 60*(len(terms)-1), 96), 255)
        pen = ImageDraw.Draw(line)
        x = 0
        for term in terms:
            if x:
                for y in (43, 53):
                    pen.line((x+14, y, x+46, y), fill=0, width=3)
                x += 60
            line.paste(term, (x, 0))
            x += term.width
        key = f"wide-{i:03}"
        line.save(output / "images" / (key+".png"))
        rows.append(dict(id=key, math="=".join(labels), images=names))
    (output / "rules.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    generate(args.test, args.output, args.count)
