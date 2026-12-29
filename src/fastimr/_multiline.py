"""Read a cropped block of equations with one equality per row."""
from itertools import pairwise

import numpy as np
from PIL import ImageOps

from . import _display, _line


def equal_signs(marks):
    """Match the two short parallel strokes of each equality sign."""
    bars = [m for m in marks if m.w >= max(7, 5*m.h)]
    for i, a in enumerate(bars):
        for b in bars[i+1:]:
            if b.top > a.bottom + .45*a.w:
                break
            if (b.top > a.bottom and abs(a.left-b.left)+abs(a.right-b.right) <= 3
                    and .15*a.w <= b.top-a.top <= .42*a.w):
                yield (a.top+b.bottom)//2, a.w


def prepare(image):
    gray = ImageOps.autocontrast(image.convert("L"))
    bounds = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not bounds:
        return None
    gray = gray.crop(bounds)
    if gray.height > 2048 or gray.width > 8192:
        return None
    ink = np.asarray(gray) < 190
    marks = _display.components(ink)
    if len(marks) > 400:
        return None
    signs = list(equal_signs(marks))
    if not 2 <= len(signs) <= 8:
        return None

    # Select a whitespace gutter near the midpoint between equation axes.
    # Gaps inside stacked fractions can be wider than interline spacing.
    empty = np.flatnonzero(~ink.any(axis=1))
    cuts = [0]
    for (a, w), (b, v) in pairwise(signs):
        if b-a < 1.15*max(w, v):
            return None
        candidates = empty[(empty > a+.55*w) & (empty < b-.55*v)]
        if not len(candidates):
            return None
        cuts.append(int(candidates[np.abs(2*candidates-a-b).argmin()]))
    cuts.append(gray.height)

    rows = []
    for top, bottom in pairwise(cuts):
        row = gray.crop((0, top, gray.width, bottom))
        layout = _display.prepare(row)
        if layout is None:
            pixels = _line.prepare(row)
            if pixels is None:
                return None
            rows.append(pixels)
        else:
            rows.append(layout)
    return rows


class MultilineReader:
    def __init__(self, models):
        self.line = _line.LineReader(models / "line.onnx")
        self.display = _display.DisplayReader(models / "fragments.onnx")

    def read(self, blocks):
        rows = [row for block in blocks for row in block]
        lines = iter(self.line.read([row for row in rows if isinstance(row, np.ndarray)]))
        displays = iter(self.display.read([row for row in rows if isinstance(row, _display.Layout)]))
        results = []
        for block in blocks:
            readings = [next(displays if isinstance(row, _display.Layout) else lines) for row in block]
            if any(not item or item[0].count("=") != 1 for item in readings):
                results.append(None)
                continue
            body = r"\\".join(text.replace("=", "&=") for text, _ in readings)
            results.append((r"\begin{aligned}" + body + r"\end{aligned}",
                            min(confidence for _, confidence in readings)))
        return results
