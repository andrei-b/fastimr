"""Read cropped math expressions and print one JSON array in input order."""

import argparse
from dataclasses import asdict
import json

from . import Reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inline", "script", "expression", "line", "display", "scientific", "multiline"), default="inline",
                        help="inline math (default), short scripts, printed expressions, one line, a structured display, a scientific equation or multiple equations")
    parser.add_argument("images", nargs="+", help="image files, one expression per crop")
    args = parser.parse_args()
    try:
        results = Reader(mode=args.mode).recognize_many(args.images)
    except OSError as exc:
        parser.error(str(exc))
    print(json.dumps([asdict(r) if r else None for r in results], allow_nan=False))


if __name__ == "__main__":
    main()
