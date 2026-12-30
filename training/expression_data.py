"""Synthetic inline expressions with scan-scale type and print damage."""
import argparse
import json
from pathlib import Path
import random

from PIL import Image, ImageFilter

from fastimr import _expression as expr, _scientific as sci
from render import typeset
from scientific_data import degrade, formula as scientific


def formula(r):
    latin = "ABCDEFGHIKLMNOPQRSTUVWXYZUVxyzabcdefghijkmnpqrstuvw"
    greek = tuple("αβγδθλμπσφωΔΩ") + sci.GREEK
    def letter():
        return r.choice(greek) if r.random() < .32 else r.choice(latin)

    def atom():
        k = r.random()
        if k < .10:
            return [r.choice("0123456789")]
        if k < .19:
            return [r.choice(expr.BLACKBOARD), letter()]
        if k < .26:
            return [r.choice(sci.CALLIGRAPHIC)]
        if k < .42:
            return [letter(), letter()]
        if k < .56:
            return [letter(), r.choice(("_{1}", "_{i}", "_{j}", "_{n}", "^{2}", "^{n}",
                                         r"^{\infty}", r"_{\ast}", r"^{\ast}", "'"))]
        return [letter()]

    def call():
        return [r.choice(sci.CALLIGRAPHIC) if r.random()<.65 else letter(), "(",
                r.choice("0123456789") if r.random()<.65 else letter(), ")"]

    def op():
        symbol = r.choice(sci.BINARY + ("+", "-", "/", "×", r"\wedge", r"\wedge", r"\ltimes"))
        return [symbol, r.choice(expr.LOWER)] if r.random()<.40 else [symbol]

    k = r.random()
    if k < .12:
        return scientific(r)
    if k < .37:
        relation = r.choice((r"\longrightarrow", r"\rightarrow", r"\mapsto",
                             r"\longrightarrow", r"\Rightarrow", r"\leftrightarrow"))
        left = atom() if r.random()<.75 else call()
        right = left if r.random()<.30 else (atom() if r.random()<.75 else call())
        body = left + [relation] + right
        if r.random()<.35:
            body = [letter(), ":"] + body
    elif k < .61:
        rel = r.choice(("=", "=", "=", "<", ">", "≤", "≥", "≠", r"\sim", r"\cong", r"\equiv", r"\in"))
        body = atom() + (op() + atom() if r.random() < .40 else []) + [rel] + atom()
    elif k < .75:
        body = call() + [r.choice(("/", r"\wedge", "×", r"\circ"))] + call()
        if r.random()<.55:
            body += [r.choice(("×", r"\otimes", r"\ltimes", "/"))] + call()
    elif k < .90:
        body = atom() + op() + atom()
    else:
        body = ([letter()] if r.random()<.66 else []) + [r.choice((r"\wedge", r"\vee", r"\otimes", "×")), r.choice(expr.LOWER)]
    if r.random()<.35:
        body.append(r.choice(".,:;"))
    return body


def alternate(rng):
    # Include adjacent Greek letters, repeated function names and indexed operations.
    greek = tuple("αβγδθλμπσφω") + sci.GREEK
    letter = lambda: rng.choice("ABCDEFGHIKLMNOPRSTUVWXYZ")
    cal = rng.choice(sci.CALLIGRAPHIC)
    def call():
        return [cal, "(", rng.choice("0123456789"), ")"]
    k = rng.random()
    if k < .20:
        a, b = rng.choice(greek), rng.choice(greek)
        body = [a, b, "=", rng.choice([a, b, rng.choice(greek)])]
    elif k < .47:
        body = call() + [rng.choice(("/", "×", r"\longrightarrow", r"\ltimes"))] + call()
        if rng.random() < .6:
            body += [rng.choice(("×", r"\wedge", r"\otimes"))] + call()
    elif k < .83:
        body = [letter(), rng.choice((r"\wedge", r"\vee", r"\otimes", r"\wedge", "×")),
                "_{" + cal + "}"]
        if rng.random() < .60:
            body.append(letter())
    else:
        body = [letter(), "=", rng.choice(expr.BLACKBOARD), letter()]
    if rng.random() < .5:
        body.append(rng.choice(".,:;"))
    return body


def generate(root, shards, script_font=None):
    seen = set()
    if script_font:
        for path in root.glob("*/labels.json"):
            if not path.parent.name.startswith("alt-"):
                seen.update(json.loads(path.read_text()).values())
    names = ["dev", "test"] + [f"train-{k:03}" for k in range(shards)]
    for i, name in enumerate(names):
        if script_font:
            name = "alt-" + name
        folder = root / name
        rng = random.Random(63100+i)
        targets, labels = {}, {}
        while len(labels) < (500 if i == 0 else 1000 if i == 1 else 2000):
            tokens = alternate(rng) if script_font else formula(rng)
            text = sci.latex(tokens)
            if text in seen:
                continue
            seen.add(text)
            key = f"{len(labels):04}.png"
            labels[key] = text
            targets[key] = [expr.INDEX[t] for t in tokens]
        packages = ("amssymb",) + (("lmodern",) if i % 3 == 1 else ())
        typeset(folder, labels, rng, dpi=216, packages=packages, amsmath=True, script_font=script_font,
                styles=("", "", "", r"\small ", r"\boldmath ", r"\large "))
        for key in labels:
            path = folder / key
            with Image.open(path) as im:
                height = rng.randint(12, 24) if rng.random()<.82 else im.height
                crop = im.resize((max(1, round(im.width*height/im.height)), height), Image.Resampling.LANCZOS)
            if rng.random()<.40:
                threshold = rng.randint(123, 194)
                crop = crop.point(lambda v: 255 if v > threshold else 0)
                crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(.25,.65)))
            crop = degrade(crop, rng)
            crop.save(path, compress_level=1)
        (folder / "targets.tmp").write_text(json.dumps(targets))
        (folder / "targets.tmp").replace(folder / "targets.json")
        print(name, len(labels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--script-font", type=Path, help="Render additional shards with rsfs10.ttf")
    parser.add_argument("--shards", type=int, default=14)
    args = parser.parse_args()
    generate(args.out, args.shards, args.script_font)
