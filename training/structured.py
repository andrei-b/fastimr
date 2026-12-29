"""Generate and score nested expressions, bracketed matrices and aligned equations."""
import argparse
from pathlib import Path
import random

from benchmark import evaluate, labels
from fastimr import Reader
from render import typeset


def nested(r):
    x, y = r.sample("xyzabct", 2)
    a, b = str(r.randint(1, 9)), str(r.randint(1, 9))
    return r.choice([
        rf"\frac{{{a}}}{{{b}+\frac{{{x}}}{{{y}}}}}",
        rf"\frac{{\frac{{{x}}}{{{a}}}}}{{{b}}}",
        rf"\frac{{\sqrt{{{x}+{a}}}}}{{{b}}}",
        rf"\frac{{{a}}}{{\sqrt{{{x}+{b}}}}}",
        rf"\sqrt{{\frac{{{x}}}{{{b}}}}}",
        rf"\sqrt{{\frac{{{x}+{a}}}{{{y}-{b}}}}}",
        rf"\sqrt{{{a}+\sqrt{{{x}+{b}}}}}",
        rf"\frac{{\frac{{{a}}}{{{b}}}}}{{\frac{{{x}}}{{{y}}}}}",
    ])


def matrix(r):
    env = r.choice(["pmatrix", "bmatrix"])
    n, m = r.randint(2, 4), r.randint(1, 4)
    prefix = r.choice(["", "", "A=", "B="])
    def entry():
        return r.choice([r.choice("0123456789"), r.choice("xyzabcdef"), str(r.randint(-8, 24))])
    entries = r"\\".join("&".join(entry() for _ in range(m)) for _ in range(n))
    return prefix + rf"\begin{{{env}}}" + entries + rf"\end{{{env}}}"


def aligned(r):
    rows = []
    for x in "xyz"[:r.randint(2, 3)]:
        n, m = str(r.randint(1, 9)), str(r.randint(1, 9))
        rows.append(r.choice([
            x+"+"+n+"&="+m, n+x+"-"+m+"&="+n, x+"^{2}&="+n,
            x+r"&=\sqrt{"+n+"+"+m+"}", x+rf"&=\frac{{{n}}}{{{m}}}",
        ]))
    return r"\begin{aligned}" + r"\\".join(rows) + r"\end{aligned}"


GENERATORS = {"nested": nested, "matrix": matrix, "aligned": aligned}
RESOLUTIONS = (144, 216, 288, 360)
SPLITS = {
    "dev": (4000, [(216, 72)]),
    "validation": (4500, [(dpi, 50) for dpi in RESOLUTIONS]),
    "test": (5100, [(dpi, 50) for dpi in RESOLUTIONS]),
}


def generate(root):
    seen = set()
    for split, (seed, settings) in SPLITS.items():
        for dpi, count in settings:
            rng = random.Random(seed + dpi)
            for name, generator in GENERATORS.items():
                samples = {}
                while len(samples) < count:
                    value = generator(rng)
                    if value not in seen:
                        seen.add(value)
                        samples[f"{len(samples):04}.png"] = value
                typeset(root / f"{split}-{dpi}" / name, samples, rng, rows=8, dpi=dpi,
                        styles=("", "", r"\small ", r"\large "), amsmath=True,
                        math_styles=(r"\displaystyle ",))


def score(root, split):
    for name in GENERATORS:
        reader = Reader("multiline" if name == "aligned" else "display")
        cases = {}
        for dpi, _ in SPLITS[split][1]:
            folder = root / f"{split}-{dpi}" / name
            cases.update({folder / path: label for path, label in labels(folder).items()})
        print(name, end=" ", flush=True)
        evaluate(reader, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--score", choices=SPLITS)
    args = parser.parse_args()
    if args.score:
        score(args.data, args.score)
    else:
        generate(args.data)
