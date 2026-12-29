"""Segment one typeset display into symbols and horizontal CTC fragments."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from . import _line


@dataclass(eq=False)
class Mark:
    left: int
    top: int
    right: int
    bottom: int
    runs: list

    @property
    def w(self):
        return self.right - self.left

    @property
    def h(self):
        return self.bottom - self.top


def components(mask):
    """Join overlapping ink runs on adjacent rows (8-connectivity)."""
    edges = np.diff(mask, axis=1, prepend=False, append=False)
    if np.count_nonzero(edges) > 40000:  # Skip noisy or page-sized inputs.
        return []
    rows, xs = np.nonzero(edges)
    runs = list(zip(xs[::2].tolist(), xs[1::2].tolist(), rows[::2].tolist()))
    parent = list(range(len(runs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    start = 0
    for i, (left, right, y) in enumerate(runs):
        while start < i:
            a, b, row = runs[start]
            if row == y or (row == y-1 and b >= left):
                break
            start += 1
        for j in range(start, i):
            a, _, row = runs[j]
            if row == y or a > right:
                break
            parent[root(j)] = i

    groups = {}
    for i, run in enumerate(runs):
        groups.setdefault(root(i), []).append(run)
    marks = []
    for group in groups.values():
        left, right, rows = zip(*group)
        marks.append(Mark(min(left), rows[0], max(right), rows[-1]+1, group))
    return marks


def symbol(m):
    """Distinguish large operators by their normalized stroke positions."""
    if m.h < 14:
        return None
    top = mid = bottom = 0
    for a, b, y in m.runs:
        t = (y - m.top) / m.h
        width = (b - a) / m.w
        if t < .10:
            top = max(top, width)
        elif t > .86:
            bottom = max(bottom, width)
        elif .44 < t < .56:
            mid = max(mid, width)
    if .75 < m.w / m.h < 1.2 and min(top, bottom) > .78 and mid < .32:
        # Follow the upper diagonal to exclude Z and open curves.
        if all(.14 < ((a+b)/2-m.left)/m.w < .46 for a, b, y in m.runs
               if .27 < (y-m.top)/m.h < .38):
            return "sum"
    if .27 < m.w / m.h < .49 and mid < .32:
        # An integral has a rising stem and curls on opposite ends.
        if all(b-a < .42*m.w and abs(((a+b)/2-m.left)/m.w - (.81 - .62*(y-m.top)/m.h)) < .23
               for a, b, y in m.runs):
            return "int"
    if top > .24 and bottom < .25 and m.w > .65*m.h:
        # The overbar starts to the right of the hook, at the top of the sign.
        if any(y <= m.top + .08*m.h and a > m.left + .24*m.h
               and b >= m.right - 1 and b-a >= .24*m.w for a, b, y in m.runs):
            return "sqrt"
    return None


def structures(marks):
    """Group each sign with its arguments, consuming each mark at most once."""
    free = set(marks)
    groups = []
    for m in sorted(marks, key=lambda mark: -mark.h):
        if m not in free:
            continue
        kind = symbol(m)
        if not kind:
            continue
        if kind == "sqrt":
            args = [[c for c in free if c.left > m.left and c.right <= m.right + 1
                     and c.top > m.top and c.bottom <= m.bottom + 1]]
            if not args[0]:
                continue
        else:
            if kind == "sum":
                near = [c for c in free if m.left - .3*m.w < (c.left+c.right)/2 < m.right + .3*m.w]
                lower = [c for c in near if c.top >= m.bottom]
                upper = [c for c in near if c.bottom <= m.top]
            else:
                near = [c for c in free if m.left + .46*m.w < c.left < m.right + .41*m.w]
                lower = [c for c in near if c.top > m.top + .67*m.h]
                upper = [c for c in near if c.bottom < m.top + .33*m.h]
            args = [lower, upper]
        groups.append((m.left, kind, args))
        free.difference_update([m], *args)

    # Examine wider bars first, so minus signs in a numerator are not dividers.
    for m in sorted(free, key=lambda mark: -mark.w):
        if m not in free or m.w < max(7, 6*m.h):
            continue
        column = [c for c in free if c is not m and m.left-1 <= c.left and c.right <= m.right+1]
        above = [c for c in column if c.bottom < m.top]
        below = [c for c in column if c.top > m.bottom]
        if above and below and len(above)+len(below) == len(column):
            groups.append((m.left, "frac", [above, below]))
            free.difference_update([m], column)
    if not groups:
        return []
    parts = []
    for x, kind, args in sorted(groups, key=lambda item: item[0]):
        prefix = [c for c in free if c.left < x]
        if prefix:
            parts.append(("text", [prefix]))
            free.difference_update(prefix)
        parts.append((kind, args))
    if free:
        parts.append(("text", [list(free)]))
    return parts


def fragment(gray, marks):
    left = min(m.left for m in marks)
    right = max(m.right for m in marks)
    top = min(m.top for m in marks)
    bottom = max(m.bottom for m in marks)
    # Keep antialiased edges while masking strokes from adjacent symbols.
    ink = gray[top:bottom, left:right].copy()
    selected = np.zeros(ink.shape, dtype=bool)
    for m in marks:
        for a, b, y in m.runs:
            selected[y-top, a-left:b-left] = True
    ink[(ink < 190) & ~selected] = 255
    return _line.prepare(Image.fromarray(ink))


def connector(marks):
    """Handle a lone binary operator between adjacent structures."""
    if len(marks) == 2:
        a, b = marks
        if min(a.w, b.w) >= 5*max(a.h, b.h) and abs(a.left-b.left)+abs(a.right-b.right) <= 3:
            return "="
    if len(marks) == 1:
        m, = marks
        if m.w >= 6*m.h:
            return "-"
        if .8 < m.w/m.h < 1.2 and any(b-a == m.w and abs(y-m.top-.5*m.h) < .15*m.h
                                     for a, b, y in m.runs):
            return "+"
    return None


def prepare(image):
    gray = ImageOps.autocontrast(image.convert("L"))
    box = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not box:
        return None
    gray = np.asarray(gray.crop(box))
    h, w = gray.shape
    if h < 14 or h > 1024 or w > 8192 or w > 32*h:
        return None
    marks = components(gray < 190)
    if len(marks) > 160:
        return None
    parts = structures(marks)
    if not parts:
        return None
    tokens = []
    for kind, args in parts:
        if kind == "text":
            op = connector(args[0])
            tokens.append(op or fragment(gray, args[0]))
            continue
        tokens.append("\\" + kind)
        for i, marks in enumerate(args):
            if not marks:
                continue
            if kind in ("int", "sum"):
                tokens.append("_^"[i])
            tokens.extend(["{", fragment(gray, marks), "}"])
        if kind in ("int", "sum"):
            tokens.append(" ")
    if any(t is None for t in tokens):
        return None
    return tokens


def assemble(layout, readings):
    """Consume every prediction, even when one invalidates the whole display."""
    words = [token if isinstance(token, str) else next(readings) for token in layout]
    if None in words:
        return None
    relations = ("=", "<", ">", r"\leq", r"\geq", r"\neq", r"\times")
    incomplete = relations + ("+", "-", " ")
    text, scores = [], []
    for word in words:
        if isinstance(word, str):
            text.append(word)
        else:
            value, score = word
            # A fragment next to a structure may end in an operator, as in
            # x= followed by a radical. A numerator or limit must be complete.
            if text and text[-1] == "{" and (value.startswith(relations) or value.endswith(incomplete)):
                return None
            text.append(value)
            scores.append(score)
    latex = "".join(text)
    if not scores or latex.startswith(relations) or latex.endswith(incomplete):
        return None
    return latex, min(scores)


class DisplayReader:
    def __init__(self, path):
        self.model = _line.LineReader(path)

    def read(self, layouts):
        images = [token for layout in layouts for token in layout if not isinstance(token, str)]
        readings = iter(self.model.read(images, fragment=True))
        return [assemble(layout, readings) for layout in layouts]
