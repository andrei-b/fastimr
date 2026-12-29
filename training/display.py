"""Generate fragments to fine-tune the line model and independent display equations."""
import argparse
from pathlib import Path
import random

from render import typeset


def fragment(r):
    var = r.choice("xyzabctijkmnuvpq" * 4 + "αβγθλμπσωΔΩABCDEFNXYZ")
    num = str(r.randrange(10))
    atom = r.choice([num, var, var, str(r.randrange(100)), var + "^{2}", num + var])
    term = r.choice("ijknmtx")
    index = r.choice("00112345")
    base = r.choice("xyzabctuvpq")
    sub = r.choice("ijk")
    return r.choice([
        base + "_{" + sub + "}", base + "_{" + sub + "}", num + sub,
        num + base + "d" + base, base + "d" + base, base + "^{2}d" + base,
        base + "_{" + sub + "}=" + num, base + r.choice("+-") + num + "d" + base,
        var, num, num, atom, atom, term + "=" + index, term + "=" + index,
        atom + r.choice("+-") + num, var + r.choice("+-") + var,
        term + "(" + term + "+" + num + ")", var + "_{" + index + "}",
        var + "^{" + index + "}", str(r.randrange(2, 10)) + var + "^{2}",
        "=" + atom, atom + "=", "=" + num, var + "=", num + r.choice("+-="),
        term + "d" + term, "d" + term, term + "^{2}d" + term,
        r.choice(["", "2", "3", "4"]) + term + "d" + term + "=",
        term + "=", term + "=" + num, atom + "+" + atom,
        r.choice(["+", "-", "="]) + var + "+" + num,
    ])


def fragments(root):
    r = random.Random(730)
    for split, count, dpi in [("train", 9400, 216), ("dev", 1200, 288)]:
        labels = {f"{i:05}.png": fragment(r) for i in range(count)}
        typeset(root / split, labels, r, dpi=dpi,
                math_styles=("", "", "", "", r"\scriptstyle "))

    # Single glyphs at limit size are especially sensitive to rasterization.
    for dpi in (144, 216, 288):
        labels = {f"{i:05}.png": r.choice("0123456789ijkmnNxyzabπmn") for i in range(960)}
        typeset(root / f"limits-{dpi}", labels, r, dpi=dpi,
                math_styles=(r"\scriptstyle ", r"\scriptstyle ", ""))


KINDS = ("fraction", "root", "sum", "integral")


def equation(kind, r):
    x = r.choice("xyzabtv")
    n, m = str(r.randint(1, 9)), str(r.randint(1, 9))
    op = r.choice("+-")
    atom = r.choice([x, n+x, x+"^{2}", x+"_{1}", n, x+op+n])
    if kind == "fraction":
        denominator = r.choice([m, x, x+op+m, m+x])
        value = rf"\frac{{{atom}}}{{{denominator}}}"
        return r.choice([value, value+"="+n, x+"="+value, value+op+rf"\frac{{{n}}}{{{m}}}"])
    if kind == "root":
        value = rf"\sqrt{{{atom}{op}{m}}}"
        return r.choice([value, x+"="+value, value+"="+n, value+op+rf"\sqrt{{{n}}}"])
    if kind == "sum":
        i = r.choice("ijk")
        lower = r.choice("0123")
        upper = r.choice(["n", "m", "N", str(r.randint(4, 20))])
        body = r.choice([i, i+"^{2}", n+i, x+"_{" + i + "}", i+"+"+n])
        return rf"\sum_{{{i}={lower}}}^{{{upper}}} {body}"
    bounds = r.choice(["", r"_{a}^{b}", rf"_{{0}}^{{{m}}}", rf"_{{1}}^{{{m}}}"])
    return rf"\int{bounds} {atom}d{x}"


def displays(root):
    seen = set()
    splits = [("validation", 60, 831, 216), ("development", 150, 964, 288)]
    splits.extend((f"test-{dpi}", 50, 2017+dpi, dpi) for dpi in (144, 216, 288, 360))
    for split, count, seed, dpi in splits:
        r = random.Random(seed)
        for kind in KINDS:
            labels = {}
            while len(labels) < count:
                value = equation(kind, r)
                if value not in seen:
                    seen.add(value)
                    labels[f"{len(labels):05}.png"] = value
            typeset(root / split / kind, labels, r, rows=16, dpi=dpi,
                    math_styles=(r"\displaystyle ",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--equations", action="store_true")
    args = parser.parse_args()
    if args.equations:
        displays(args.out)
    else:
        fragments(args.out)
