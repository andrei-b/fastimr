"""Refine FastIMR wide.onnx on scan composites, with clean examples for retention."""
import argparse
import math
import json
from pathlib import Path
import random

import torch

from benchmark_chains import distance
from export import export
from scientific_train import update
from train import LineModel, cache, batches


@torch.no_grad()
def metrics(model, data):
    exact = errors = tokens = 0
    for features, labels in batches(data):
        best = model.decode(features).argmax(-1)
        for path, target in zip(best, labels, strict=True):
            ids = [i for i in path.unique_consecutive().tolist() if i]
            exact += target == ids
            errors += distance(target, ids)
            tokens += len(target)
    return exact, errors / tokens


def quality(model, dev, clean):
    hits, error = metrics(model, dev)
    retained, clean_error = metrics(model, clean)
    print("dev", hits, round(error, 5), "clean", retained, round(clean_error, 5), flush=True)
    return (hits/sum(len(y) for _, y in dev) - error +
            retained/sum(len(y) for _, y in clean) - clean_error)


def calibrate(source, checkpoint, dev, clean, output):
    """Choose a blend on both development sets before ONNX export."""
    model = LineModel()
    model.transfer(fragments=True, source=source.resolve())
    start = {k: v.clone() for k, v in model.state_dict().items()}
    trained = torch.load(checkpoint, weights_only=True, map_location="cpu")
    best = quality(model, dev, clean)
    chosen = None
    for fraction in (.25, .5, .625, .75, .875, 1.):
        weights = {k: torch.lerp(v, trained[k], fraction) for k, v in start.items()}
        model.load_state_dict(weights)
        result = quality(model, dev, clean)
        if result > best:
            best, chosen = result, fraction
            torch.save(weights, checkpoint.with_name("selected.pt"))
    if chosen is None:
        raise ValueError("No validation gain")
    print("Selected fraction", chosen, flush=True)
    export(checkpoint.with_name("selected.pt"), output)


def train(root, replay, output, source):
    torch.manual_seed(811)
    torch.set_num_threads(2)
    rng = random.Random(811)
    model = LineModel()
    model.transfer(fragments=True, source=source.resolve())
    dev = cache(model, root / "dev")
    clean = cache(model, replay / "dev")
    train_data = []
    folders = (root / "train", root / "latex", root / "deepmath", replay / "train", root / "fonts")
    reserved = (root / "dev", root / "test", root / "latex-test", replay / "dev")
    held_out = {label for path in reserved
                for label in json.loads((path / "labels.json").read_text()).values()}
    for path in folders:
        if held_out.intersection(json.loads((path / "labels.json").read_text()).values()):
            raise ValueError(f"Training and evaluation labels overlap in {path}")
        train_data.extend(cache(model, path, rng))
        print("cached", path, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045)
    checkpoint = root / "combined.pt"

    baseline = best = quality(model, dev, clean)
    for epoch in range(4):
        if epoch in (1, 3):
            optimizer.param_groups[0]["lr"] *= .5
        loss = update(model, optimizer, train_data, rng)
        if not math.isfinite(loss):
            raise ValueError("Non-finite training loss")
        print("epoch", epoch+1, "loss", round(loss, 5), end=" ", flush=True)
        result = quality(model, dev, clean)
        if result > best:
            best = result
            torch.save(model.state_dict(), checkpoint)
    if best <= baseline:
        raise ValueError("No validation gain")
    calibrate(source, checkpoint, dev, clean, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    train(args.data, args.replay, args.output, args.source)
