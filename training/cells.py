"""Generate standalone matrix entries for the fragment training pipeline."""
import argparse
from pathlib import Path
import random
import string

from render import typeset


def entry(r):
    var = r.choice(string.ascii_letters + "abcdefijklmnpqrstuvwxyz" * 4)
    digit = str(r.randrange(10))
    return r.choice([
        var, var, var, digit, digit, str(r.randint(-50, 100)), "-" + var, "-" + digit,
        var + "=", "=" + var, digit + var, var + r.choice("+-") + digit,
        var + "_{" + r.choice("123ijk") + "}", var + "^{2}", r.choice("αβγθλμπσω"),
        str(r.randint(-300, 300)), r.choice("+-") + digit + var,
    ])


def render(root):
    rng = random.Random(465)
    for name, count, dpi in [("train", 3000, 216), ("limits-144", 1500, 144),
                             ("limits-288", 1500, 288), ("dev", 1400, 360)]:
        labels = {f"{i:05}.png": entry(rng) for i in range(count)}
        typeset(root / name, labels, rng, dpi=dpi, styles=("", "", r"\small ", r"\large "))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    render(parser.parse_args().out)
