"""Mine difficult training examples on which a remote teacher agrees with the label."""
import argparse
import base64
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from PIL import Image

from fastimr import _display, _line


def canonical(text):
    text = text.strip().removeprefix(r"\[").removesuffix(r"\]")
    text = re.sub(r"\\(?:mathrm|mathbf|mathit)\{([a-zA-Z0-9]+)\}", r"\1", text)
    text = re.sub(r"\\(?:left|right|limits|,|;|!|quad|displaystyle)", "", text)
    text = re.sub(r"\s+", "", text.strip("$ "))
    return re.sub(r"([_^])([a-zA-Z0-9])", r"\1{\2}", text)


def predict(url, path):
    image = base64.b64encode(path.read_bytes()).decode()
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,"+image}},
               {"type": "text", "text": "Formula Recognition:"}]
    payload = dict(model="PaddleOCR-VL-1.6", temperature=0, max_tokens=96,
                   messages=[{"role": "user", "content": content}])
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=40) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def mine(root, url, count):
    train = root / "train"
    rows = json.loads((train / "layouts.json").read_text())
    path = root / "teacher.jsonl"
    seen = {json.loads(line)["image"] for line in path.read_text().splitlines()} if path.exists() else set()
    # Mine against the original frozen reader even if a newer selector
    # and adapted model are already installed.
    reader = _line.LineReader(Path(_line.__file__).parent / "models" / "fragments.onnx")
    with path.open("a") as out:
        for name, row in rows.items():
            if len(seen) >= count:
                break
            if name in seen or not row["aligned"]:
                continue
            with Image.open(train / name) as image:
                layout = _display.prepare(image)
            if not layout or layout.is_matrix:
                continue
            pixels = [c.pixels for c in layout.tokens if not isinstance(c, str)]
            answer = _display.assemble(layout.tokens, iter(reader.read(pixels, fragment=True)))
            if answer and canonical(answer[0]) == canonical(row["text"]):
                continue
            text = predict(url, train / name)
            record = dict(image=name, prediction=text, target=row["text"],
                          student=answer[0] if answer else "", verified=canonical(text) == canonical(row["text"]))
            print(json.dumps(record), file=out, flush=True)
            seen.add(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("--url", required=True, help="Trusted PaddleOCR-VL chat completions endpoint")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    mine(args.layouts, args.url, args.count)
