"""Refine the print classifier with a second set of reviewed book glyphs."""
import argparse
from copy import deepcopy
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageFont
import torch
import torch.nn.functional as F

from train_alphabet import render
from train_print import PrintNet, checked, degrade, export
from fastimr import _engine, _notation, _print, _special


def type_samples(paths):
    """Include variant script capitals and similar-looking plain letters.

    These fonts use Unicode math codepoints, unlike the separate TeX
    alphabets in train_print. A missing character must not become a box
    labelled as the requested symbol.
    """
    chars = {c: _special.tex(c) for c in _print._PLAIN
             if (c.isascii() and c.isalpha()) or c in "αβγδΓλθπρφϕχψωνζξτϵε∈∉∫∞∂∑Σ∏×±≠≤≥→"}
    # These are genuine prose characters. A strong match must veto
    # replacing one of them with a similar-looking math symbol.
    chars.update(dict.fromkeys("€£$@§", _notation.OTHER))
    script = dict(B="ℬ", E="ℰ", F="ℱ", H="ℋ", I="ℐ", L="ℒ", M="ℳ", R="ℛ")
    for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        # A few script capitals were assigned before the math alphabet.
        chars[script.get(c, chr(0x1d49c+i))] = chars[chr(0x1d4d0+i)] = r"\mathcal{" + c + "}"
        for start in (0x1d400, 0x1d434, 0x1d468):
            chars[chr(start+i)] = c
            chars[chr(start+26+i)] = c.lower()
    for start in (0x1d6c2, 0x1d6fc, 0x1d736):
        for i, c in enumerate("αβγδεζηθικλμνξοπρςστυφχψω"):
            if c in chars:
                chars[chr(start+i)] = chars[c]
    for path in paths:
        count = 0
        for size in (80, 36, 59, 104):
            font = ImageFont.truetype(str(path), size)
            missing = bytes(font.getmask("\U0010ffff"))
            for c, label in chars.items():
                if size != 80 and not (label.startswith(r"\mathcal{") or c in "𝛘χ𝐱𝒙∈∫∞∂"):
                    continue
                if bytes(font.getmask(c)) == missing:
                    continue
                im = render(font, c)
                if im is not None:
                    count += 1
                    yield label, im
        if not count:
            raise ValueError(f"No supported characters in {path}")


def slant(image, slope):
    """Simulate italic figures and delimiters without clipping their tips."""
    shift = slope * image.height
    size = image.width + int(abs(shift)) + 1, image.height
    return image.transform(size, Image.Transform.AFFINE,
                           (1, slope, -max(0, shift), 0, 1, 0), Image.Resampling.BICUBIC)


@torch.no_grad()
def difficult(pool, teacher):
    """Find reviewed glyphs that the original model cannot resolve reliably."""
    focus = {}
    for i, label in enumerate(_print.LABELS):
        examples = pool[label]
        if not examples:
            continue
        pixels = np.stack([_engine.fit_glyph(np.asarray(im)) for im in examples])
        scores = torch.cat([teacher(batch)[0][:, i] for batch in torch.from_numpy(pixels)[:, None].split(128)])
        focus[label] = [im for im, p in zip(examples, scores.tolist(), strict=True) if p < .8]
    return focus


def views(pool, rng, italic, focus):
    """Keep sharp originals and redraw noisy, smaller views every epoch."""
    pixels, labels = [], []
    for i, label in enumerate(_print.LABELS):
        instances = pool[label]
        if not instances:
            continue
        extra = focus.get(label, ())
        limit = min(320, max(24, 2 * len(instances)))
        originals = rng.sample(instances, min(len(instances), limit // 2))
        # Bound hard-example sampling so one mislabeled or damaged glyph
        # cannot dominate a rare letter's training set.
        take = min(limit // 4, len(extra))
        if take:
            originals.extend(rng.sample(extra, take))
            limit += 2 * take
        for j in range(limit):
            if j < len(originals):
                glyph = _engine.fit_glyph(np.asarray(originals[j]))
            else:
                source = rng.choice(extra if j >= limit-take else instances)
                if italic and rng.random() < italic:
                    slope = rng.uniform(.10, .36) if label.isdigit() or label in (r"\{", r"\}") else rng.uniform(-.14, .16)
                    source = slant(source, slope)
                glyph = degrade(source, rng)
            if glyph is not None:
                pixels.append(glyph)
                labels.append(i)
    if not pixels:
        raise ValueError("No usable reviewed training glyphs")
    return torch.from_numpy(np.stack(pixels))[:, None], torch.tensor(labels)


def load_replay(path):
    with np.load(path, allow_pickle=False) as data:
        if "labels" in data and list(data["labels"]) != list(_print.LABELS):
            raise ValueError("Replay alphabet does not match the print reader")
        x, y = torch.from_numpy(data["x"]), torch.from_numpy(data["y"])
    if (x.dtype != torch.float32 or y.dtype != torch.long or not len(x)
            or x.shape != (len(x), 1, 24, 24) or y.shape != (len(x),)
            or y.min() < 0 or y.max() >= len(_print.LABELS)):
        raise ValueError("Invalid print replay samples")
    return x, y


def load_model(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if list(state.get("labels", _print.LABELS)) != list(_print.LABELS):
        raise ValueError("Checkpoint alphabet does not match the print reader")
    model = PrintNet()
    model.load_state_dict(state["model"])
    return model


def refine(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    pool = checked(args.reviewed)
    for label, im in type_samples(args.typeface):
        pool[label].append(im)
    previous = checked(args.previous) if args.previous else None
    x, y = load_replay(args.replay)
    model = load_model(args.checkpoint)
    # On a second refinement pass, keep the original training distribution
    # anchored to its own checkpoint instead of accumulating teacher drift.
    teacher = (load_model(args.teacher) if args.teacher else deepcopy(model)).eval().requires_grad_(False)
    focus = difficult(pool, teacher) if args.focus else {}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * .125)
    args.output.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    print("epoch replay reviewed replay_acc reviewed_acc seconds", flush=True)
    for epoch in range(args.epochs):
        new, target = views(pool, rng, args.italic, focus)
        ids = torch.randperm(len(x))[:args.count]
        replay, labels = x[ids], y[ids]
        if previous is not None:
            # Separate sampling keeps frequent symbols from the newest
            # book from displacing earlier examples of the same class.
            prior, truth = views(previous, rng, args.italic, {})
            replay = torch.cat((replay, prior))
            labels = torch.cat((labels, truth))
        samples = torch.cat((replay, new))
        labels = torch.cat((labels, target))
        hits = [0, 0]
        model.train()
        for batch in torch.randperm(len(samples)).split(96):
            ink = samples[batch]
            ink = ink + .025 * torch.randn_like(ink)
            truth = labels[batch]
            pred = model(ink)
            loss = F.cross_entropy(pred, truth)
            old = batch < len(replay)
            # Retain soft targets only on the earlier training distribution.
            # New book examples may correct a confident old mistake.
            if args.keep and old.any():
                scores = teacher.classes(teacher.encoder(ink[old]))
                loss = loss + args.keep * 4 * F.kl_div(
                    F.log_softmax(pred[old] / 2, dim=1), F.softmax(scores / 2, dim=1),
                    reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct = pred.detach().argmax(1) == truth
            hits[0] += correct[old].sum().item()
            hits[1] += correct[~old].sum().item()
        schedule.step()
        print(epoch+1, len(replay), len(new), round(hits[0]/len(replay), 4), round(hits[1]/len(new), 4),
              round(time.monotonic()-start, 1), flush=True)
        export(model, x[:1], args.output / f"print-{epoch+1}.onnx")
        torch.save({"model": model.state_dict(), "labels": list(_print.LABELS)},
                   args.output / f"epoch-{epoch+1}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--count", type=int, default=24000, help="Replay samples per epoch")
    parser.add_argument("--lr", type=float, default=.00028)
    parser.add_argument("--keep", type=float, default=.45, help="Weight of the old model's soft targets")
    parser.add_argument("--teacher", type=Path, help="Original print checkpoint for replay and hard-example selection")
    parser.add_argument("--previous", type=Path, help="Earlier reviewed glyphs to augment and replay with soft targets")
    parser.add_argument("--typeface", action="append", type=Path, default=[],
                        help="Unicode math font for extra variant letterforms (repeatable)")
    parser.add_argument("--italic", type=float, default=0., help="Fraction of augmented glyphs to slant")
    parser.add_argument("--focus", action="store_true", help="Resample uncertain reviewed glyphs")
    parser.add_argument("--seed", type=int, default=9749)
    args = parser.parse_args()
    if not 0 <= args.italic <= 1:
        parser.error("--italic must be between zero and one")
    if min(args.epochs, args.threads, args.count, args.lr) <= 0 or args.keep < 0:
        parser.error("Use positive training parameters and a nonnegative --keep")
    refine(args)
