"""Save free-running predictions on verified full crops for LaTeX or MathML scoring."""
import argparse
import json
from pathlib import Path
import time

from fastimr import Reader


def evaluate(reader, root, output):
    rows = (root / "rules.jsonl").read_text().splitlines()
    start = time.monotonic()
    with output.open("x") as stream:
        for i, line in enumerate(rows):
            row = json.loads(line)
            name = row["id"]
            if Path(name).name != name:
                raise ValueError(f"Invalid crop name {name}")
            path = root / "images" / (name + ".png")
            tick = time.monotonic()
            result = reader.recognize(path)
            record = dict(id=name, ref=row["math"].strip("$"), pred=result.latex if result else "",
                          confidence=result.confidence if result else None, seconds=time.monotonic()-tick)
            print(json.dumps(record), file=stream, flush=True)
            print(i+1, len(rows), round(time.monotonic()-start, 1), name, record["pred"][:60], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spatial-dir", type=Path)
    parser.add_argument("--single-pass", action="store_true", help="compare with the whole-crop decoder")
    args = parser.parse_args()
    reader = Reader("spatial", spatial_dir=args.spatial_dir, single_pass=args.single_pass)
    evaluate(reader, args.verified, args.output)
