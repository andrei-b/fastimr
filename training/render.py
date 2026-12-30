"""Generate reproducible training and evaluation sets of typeset equation lines."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

# Never train on the public smoke-test expressions.
EXCLUDE = {"12+34=46", "19-7=12", "3<5", "x^{2}+1=10", "a_{1}+a_{2}=7"}
LETTERS = "xyzabcijkmnptuvwrstqdefghloABCDEFGHIJKLMNOPQRSTUVWXYZ"
GREEK = "αβγδθλμπσφωΔΩ"
COMMANDS = dict(zip(GREEK + "≤≥≠×", "alpha beta gamma delta theta lambda mu pi sigma phi omega Delta Omega leq geq neq times".split(), strict=True))


def formula(r):
    def number():
        return str(r.randrange(r.choice([10, 10, 100, 100, 1000])))

    def atom():
        if r.random() < .32:
            return number()
        letter = r.choice(LETTERS + "xyzabcijkmnpt" * 4 + GREEK * 2)
        term = (str(r.randint(2, 9)) if r.random() < .18 else "") + letter
        if r.random() < .5:
            role = r.choice("_^")
            index = r.choice("0123456789ijkmn" + ("0123ij" if role == "_" else "2233n"))
            term += role + "{" + index + "}"
        return term

    def side():
        value = atom()
        for _ in range(r.choice([0, 0, 0, 1, 1, 1, 2])):
            value += r.choice(["+", "-", "+", "-", "×", ""]) + atom()
        if r.random() < .15:
            value = r.choice(["", "2", "3", "x", ""]) + "(" + value + ")" + r.choice(["", "", "^{2}"])
        return value

    relation = r.choice("========<>≤≥≠")
    if r.random() < .23:
        body = number()
        for _ in range(r.randint(0, 3)):
            body += r.choice("+-×") + number()
        return body + relation + number()
    return side() + relation + side()


def tex(s):
    return "".join("\\" + COMMANDS[c] + " " if c in COMMANDS else c for c in s)


def render(out, samples, seed):
    r = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    labels = {}
    seen = set(EXCLUDE)
    while len(labels) < samples:
        expr = formula(r)
        if expr not in seen:
            seen.add(expr)
            labels[f"{len(labels):05}.png"] = expr
    typeset(out, labels, r)


def typeset(out, labels, rng, *, rows=32, dpi=144, amsmath=False, packages=(),
            styles=("", "", "", "", r"\boldmath ", r"\small ", r"\large "), math_styles=("",),
            script_font=None, page_width=420):
    out.mkdir(parents=True, exist_ok=True)
    if 1024 % rows or dpi % 72:
        raise ValueError("Use row counts dividing 1024 and resolutions in multiples of 72 dpi")
    # TeX points are converted to PDF points by using bp for page and row sizes.
    height = 1024 // rows
    scale = dpi // 72
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        lines = [r"""\documentclass[12pt]{article}
\usepackage[paperwidth=%dbp,paperheight=1024bp,margin=0bp]{geometry}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\topskip}{0pt}""" % page_width]
        if amsmath:
            lines.append(r"\usepackage{amsmath}")
        for package in packages:
            lines.append(r"\usepackage{" + package + "}")
        if script_font is not None:
            # Map the alternate uppercase alphabet onto the same \mathcal labels.
            shutil.copyfile(script_font, path / "script.ttf")
            subprocess.run(["ttf2tfm", "script.ttf", "-q", "-p", "8r.enc", "script.tfm"],
                           cwd=tmp, check=True, capture_output=True)
            lines.extend([r"\pdfmapline{+script <8r.enc <script.ttf}",
                          r"\DeclareFontFamily{U}{extra}{}",
                          r"\DeclareFontShape{U}{extra}{m}{n}{<->script}{}",
                          r"\DeclareMathAlphabet{\altcal}{U}{extra}{m}{n}",
                          r"\renewcommand{\mathcal}{\altcal}"])
        lines.extend([r"\begin{document}", r"\offinterlineskip"])
        for i, expr in enumerate(labels.values()):
            if i and i % rows == 0:
                lines.append(r"\newpage")
            style = rng.choice(styles)
            math = rng.choice(math_styles) if len(math_styles) > 1 else math_styles[0]
            lines.append(r"\vbox to %dbp{\vfil\hbox to %dbp{\hfil " % (height, page_width) + style +
                         "$" + math + tex(expr) + r"$\hfil}\vfil}")
        lines.append(r"\end{document}")
        (path / "lines.tex").write_text("\n".join(lines))
        subprocess.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                        "-halt-on-error", "lines.tex"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["mutool", "draw", "-q", "-r", str(dpi), "-c", "gray", "-o",
                        "sheet%d.pgm", "lines.pdf"], cwd=tmp, check=True)
        for i, name in enumerate(labels):
            if i % rows == 0:
                with Image.open(path / f"sheet{i//rows+1}.pgm") as page:
                    sheet = page.copy()
            y = (i % rows) * height * scale
            crop = sheet.crop((0, y, page_width * scale, y + height * scale))
            box = crop.point(lambda v: 255 if v < 230 else 0).getbbox()
            if not box or min(box[:2]) == 0 or box[2] == page_width * scale or box[3] == height * scale:
                raise ValueError(f"Clipped line {i}: {labels[name]}, {box}")
            crop.crop(box).save(out / name, compress_level=1)
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    render(args.out, args.samples, args.seed)
