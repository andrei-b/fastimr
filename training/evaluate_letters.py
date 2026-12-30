"""Measure compact printed letters and paired indices on independent TeX renderings."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import re
import subprocess
import tempfile

from PIL import Image, ImageFilter

from fastimr import Reader

HEADER = r"""\documentclass[10pt]{article}
\usepackage{amsmath,amssymb}
\usepackage[paperwidth=46mm,paperheight=15mm,margin=2mm]{geometry}
\pagestyle{empty}
\newcommand{\sample}[1]{\vspace*{\fill}\centerline{$#1$}\vspace*{\fill}\newpage}
\begin{document}
"""
GREEK = tuple("\\" + s for s in (
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu "
    "xi pi rho sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega"
).split())


def samples(seed):
    rng = random.Random(seed)
    bases = "STgFGRMABCHp"
    latin = "ijklmnprstabcd"
    greek = GREEK[:26]
    for name in GREEK:
        yield "Greek bases", name + rng.choice(["_{i}", "_{1}", "^{2}", "(x)"])
        yield "Greek arguments", rng.choice("TPQgf") + "(" + name + ")"
    for group in ("Latin pairs", "Greek pairs", "Mixed pairs", "Greek bases with Latin pairs"):
        for _ in range(64):
            base = rng.choice(greek) if group.startswith("Greek bases") else rng.choice(bases)
            chars = [rng.choice(latin), rng.choice(latin)]
            if group == "Greek pairs":
                chars = [rng.choice(greek), rng.choice(greek)]
            if group == "Mixed pairs":
                chars[rng.randrange(2)] = rng.choice(greek)
            yield group, base + rng.choice("_^") + "{" + " ".join(chars) + "}"
    for _ in range(64):
        base, char = rng.choice(bases), rng.choice(latin)
        yield "Latin controls", rng.choice([f"{base}({char})", f"{base}_{{{char}}}",
                                             f"{base}^{{{char}}}", f"{base}_{{{char}}}b"])


def boundaries():
    """Compare two-letter indices with identical letters on different baselines."""
    cases = list(product("TFXAgB", ("i", "j", r"\mu"), "xjnavk"))
    for base, first, second in cases:
        yield "Baseline products", base + "_{" + first + "}" + second
    for base, first, second in cases:
        yield "Subscripts", base + "_{" + first + " " + second + "}"


def render(root, examples, seed, *, clean=False):
    tex = HEADER + "".join(r"\sample{" + ref + "}\n" for _, ref in examples) + r"\end{document}"
    (root / "formulas.tex").write_text(tex)
    subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", "formulas.tex"],
                   cwd=root, check=True, stdout=subprocess.DEVNULL)
    rng = random.Random(seed)
    images = []
    resolutions = (192,) if clean else (144, 192, 240)
    for dpi in resolutions:
        subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-png", "formulas.pdf", str(dpi)],
                       cwd=root, check=True)
    for i in range(len(examples)):
        dpi = rng.choice(resolutions)
        with Image.open(root / f"{dpi}-{i+1:03}.png") as image:
            im = image.convert("L")
        if i % 2 and not clean:
            im = im.filter(ImageFilter.GaussianBlur(.42))
            threshold = rng.randint(125, 185)
            im = im.point(lambda v: 255 if v > threshold else 0)
        images.append(im)
    return images


def tokens(latex):
    # A TeX command must end before a following Latin index letter.
    return re.findall(r"\\[a-zA-Z]+|\S", latex)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=631)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--boundaries", action="store_true", help="Check subscript placement at 192 dpi")
    args = parser.parse_args()
    examples = list(boundaries() if args.boundaries else samples(args.seed))
    with tempfile.TemporaryDirectory() as work:
        images = render(Path(work), examples, args.seed, clean=args.boundaries)
    results = Reader().recognize_many(images)
    rows = []
    counts, matches = Counter(), Counter()
    for (group, ref), result in zip(examples, results, strict=True):
        pred = result.latex if result else ""
        counts[group] += 1
        matches[group] += tokens(pred) == tokens(ref)
        rows.append(dict(group=group, ref=ref, pred=pred))
    for group in counts:
        print(group, matches[group], "/", counts[group])
    if args.boundaries:
        half = len(examples) // 2
        print("False merges", sum(tokens(row["pred"]) == tokens(pair["ref"])
                                  for row, pair in zip(rows[:half], rows[half:], strict=True)))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
