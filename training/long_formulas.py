"""Generate wide single-line formulas, retaining full-size symbols at both ends."""
import argparse
from pathlib import Path
import random

from render import typeset


MODES = {"algebra": "line", "arrows": "scientific", "fractions": "display", "sums": "line"}


def formula(rng, kind):
    variables = "abcdmnptuvxyz"

    def term():
        letter = rng.choice(variables)
        coeff = rng.choice(["", "", "2", "3", "5"])
        return coeff + letter + rng.choice(["", "", "^{2}", "_{i}", "_{1}", "^{3}"])

    if kind == "algebra":
        def side():
            return term() + "".join(rng.choice("+-") + term() for _ in range(rng.randint(4, 8)))
        return side() + "=" + side()
    if kind == "arrows":
        def group():
            return rng.choice("ABCDEFGHLMNPQRSTUV") + rng.choice(["", "_{i}", "^{2}", "(x)", "(y)"])
        return r"\longrightarrow ".join(group() for _ in range(rng.randint(8, 13)))
    if kind == "fractions":
        def ratio():
            return r"\frac{" + rng.choice(variables) + "}{" + rng.choice(variables) + "}"
        return "+".join(ratio() for _ in range(rng.randint(7, 11))) + "=" + term()
    if kind == "sums":
        return "+".join(str(rng.randint(10, 999)) for _ in range(rng.randint(11, 20))) + "=" + str(rng.randint(100, 9999))
    raise ValueError(kind)


def generate(root, seed, count):
    rng = random.Random(seed)
    for kind in MODES:
        labels = {f"{i:04}.png": formula(rng, kind) for i in range(count)}
        typeset(root / kind, labels, rng, page_width=1100, rows=16, math_styles=(r"\displaystyle ",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=614)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--score", action="store_true", help="Score existing crops without regenerating")
    args = parser.parse_args()
    if args.score:
        from benchmark import evaluate, labels
        from fastimr import Reader
        for kind, mode in MODES.items():
            folder = args.out / kind
            print(kind, mode, end=" ", flush=True)
            evaluate(Reader(mode), {folder / key: value for key, value in labels(folder).items()})
    else:
        generate(args.out, args.seed, args.count)
