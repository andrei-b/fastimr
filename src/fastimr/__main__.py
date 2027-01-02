"""Read cropped math expressions and print one JSON array in input order."""

import argparse
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json

from . import ConfidenceModel, Reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    try:
        release = version("fastimr")
    except PackageNotFoundError:
        release = "source checkout"
    parser.add_argument("--version", action="version", version=f"FastIMR {release}")
    parser.add_argument("--mode", default="inline",
                        choices=("inline", "script", "expression", "line", "display",
                                 "spatial", "scientific", "multiline"),
                        help="reader for a batch of cropped expressions (default inline)")
    parser.add_argument("--single-pass", action="store_true", help="disable recursive windows in spatial mode")
    parser.add_argument("--spatial-dir", help="local base model directory for --mode spatial")
    parser.add_argument("--confidence-model", help="optional review model JSON for --mode inline")
    parser.add_argument("images", nargs="+", help="image files, one expression per crop")
    args = parser.parse_args()
    try:
        review = ConfidenceModel(args.confidence_model) if args.confidence_model else None
        reader = Reader(mode=args.mode, spatial_dir=args.spatial_dir, single_pass=args.single_pass,
                        confidence_model=review)
        results = reader.recognize_many(args.images)
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))
    records = [asdict(r) if r else None for r in results]
    for row in records:
        if row and row["review_confidence"] is None:
            del row["review_confidence"]
    print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
