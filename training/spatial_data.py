"""Build book and composite splits for the spatial reader, then freeze the vision features."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch


def load_model(source, weights):
    sys.path.insert(0, str(source.resolve()))
    from mineru.model.mfr.unimernet.unimernet_hf import UnimernetModel

    return UnimernetModel.from_pretrained(str(weights.resolve()), local_files_only=True).eval().requires_grad_(False)


def split_data(layouts, books):
    dev = books / "development"
    splits = json.loads((dev / "views.json").read_text())["records"]
    rng = random.Random(604)
    rows = [json.loads(s) for s in (dev / "rules.jsonl").read_text().splitlines()]
    rng.shuffle(rows)
    counts = {}
    for row in rows:
        key = row["id"]
        group = key.split("-")[0]
        if group not in ("reviewed", "unimer"):
            continue
        name = splits[key]["split"]
        if name not in ("train", "development"):
            raise ValueError(f"Unknown split {name}")
        split = "train" if name == "train" else "dev"
        quota = 24 if split == "train" else 8
        if counts.get((split, group), 0) >= quota or len(row["math"]) > 180:
            continue
        counts[split, group] = counts.get((split, group), 0)+1
        yield split, group, dev / "images" / (key+".png"), row["math"].strip("$ ")
    for split, count in (("train", 56), ("dev", 14)):
        data = layouts / split
        for key, row in list(json.loads((data / "layouts.json").read_text()).items())[:count]:
            yield split, "composite", data / key, row["text"]


def cache(source, weights, rows, out):
    torch.set_num_threads(3)
    model = load_model(source, weights)
    out.mkdir(exist_ok=True, parents=True)
    records, seen = [], set()
    start = time.monotonic()
    with torch.no_grad():
        for split, kind, path, text in rows:
            if split not in ("train", "dev"):
                raise ValueError("Cache only training and development examples")
            ids = model.tokenizer.tokenizer(text, return_tensors="pt").input_ids
            if not 3 <= ids.shape[1] <= 256:
                continue
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im).convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("L")
            identity = (image.size, hashlib.sha256(image.tobytes()).digest())
            if identity in seen:
                continue
            seen.add(identity)
            pixels = model.transform(np.asarray(image))[None].repeat(1, 3, 1, 1)
            grid = model.get_encoder()(pixel_values=pixels, return_dict=True).last_hidden_state
            if grid.shape != (1, 126, 768):
                raise ValueError(f"Unexpected spatial grid shape {grid.shape}")
            name = f"{len(records):04}.npz"
            np.savez(out / name, grid=grid.numpy(), ids=ids.numpy())
            records.append(dict(split=split, kind=kind, source=path.name, text=text, features=name))
            if len(records) % 10 == 0:
                print(len(records), round(time.monotonic()-start, 1), flush=True)
    (out / "records.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "layouts", "books", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cache(args.source, args.weights, split_data(args.layouts, args.books), args.output)
