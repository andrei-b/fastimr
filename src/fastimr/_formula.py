"""Whole-formula CTC in reading order, with structural positions from the 2D parser."""
from dataclasses import dataclass
import re

import numpy as np

from . import _line, _special

SIGNS = {**_special.BINARY, **_special.RELATION}
STRUCTURE = (r"\frac", r"\sqrt", r"\sum_{", r"\int_{", "}^{", "{", "}")
SYMBOLS = (*_line.SYMBOLS, *(s for s in SIGNS if s not in _line.SYMBOLS), *STRUCTURE)
INDEX = {s: i for i, s in enumerate(SYMBOLS)}
COMMANDS = {_special.tex(c): c for c in SIGNS}
TOKEN = re.compile(r"\\(?:sum|int)_\{|\}\^\{|[_^]\{[A-Za-z0-9]\}|\\[A-Za-z]+|[^\s]")
LIMIT = 3072


def tokens(text):
    return [COMMANDS.get(t, t) for t in TOKEN.findall(text)]


def latex(ids):
    return _special._join([_special.tex(s) if s in SIGNS or s in _line.GLYPHS else s
                           for s in (SYMBOLS[i] for i in ids)])


@dataclass
class Strip:
    pixels: np.ndarray
    markers: dict
    spans: list

    def aligned(self, target):
        # A mis-segmented training image cannot be aligned to a different
        # nesting of bounds, numerators and denominators.
        return [v for v in target if v in STRUCTURE] == [
            v for v in self.markers.values() if v in STRUCTURE]


def strip(parts, height=26):
    """Place ink regions and geometric markers on the same CTC time axis.

    Only image-derived regions are used here, both for training and inference.
    A flat formula remains one continuous image, including its operators.
    """
    pieces, markers, spans = [], {}, []
    steps = 0
    pending = ""
    for part in [*parts, None]:
        if isinstance(part, str):
            pending += part
            continue
        for symbol in tokens(pending):
            if symbol not in STRUCTURE and symbol not in "+-=":
                return None
            # One marker and one blank separate consecutive identical braces.
            markers[steps] = symbol
            pieces.append(np.zeros((1, _line.HEIGHT, 8), np.float32))
            steps += 2
        pending = ""
        if part is None:
            break
        image = part.ink
        view = _line.prepare(image, height)
        if view is None:
            return None
        ink = np.flatnonzero((view[0] > .2).any(axis=0))
        if not len(ink):
            return None
        n = min(view.shape[-1] // 4, (int(ink[-1])+8)//4)
        pieces.append(view[:, :, :4*n])
        spans.append((steps, steps+n))
        steps += n
        if steps*4 > LIMIT:
            return None
    if not spans or steps*4 > LIMIT:
        return None
    pad = (-steps) % 16
    pieces.append(np.zeros((1, _line.HEIGHT, pad*4), np.float32))
    return Strip(np.concatenate(pieces, axis=-1), markers, spans)


def _readings(logits, seq):
    """Keep the original span boundaries so a failed region cannot disappear."""
    words = []
    for left, right in seq.spans:
        ids, peaks = _line.collapse(logits[left:right])
        if not ids or any(SYMBOLS[i] in STRUCTURE for i in ids):
            words.append(None)
            continue
        scores = np.asarray(peaks)
        words.append((tuple(SYMBOLS[i] for i in ids), float(np.exp(np.log(scores).mean())), min(peaks)))
    return words


def _votes(views):
    groups = {}
    for item in views:
        if item:
            groups.setdefault(item[0], []).append(item)
    return sorted(groups.values(), key=lambda g: (len(g), max(item[1] for item in g)), reverse=True)


def _valid_chain(parts):
    if len(parts) < 7 or len(parts) > 96:
        return False
    # All special binary operators have the same syntactic constraints as
    # a product. Use the existing checks for balanced grouping and scripts.
    ids = [INDEX["×"] if c in SIGNS else INDEX[c] for c in parts]
    if parts[0] in SIGNS or parts[-1] in SIGNS or any(t in STRUCTURE for t in parts):
        return False
    if sum(c in SIGNS or c in "+-=" for c in parts) < 3:
        return False
    return bool(_line.validate(ids, [1.] * len(ids), fragment=False))


class FormulaReader:
    def __init__(self, models):
        self.model = _line.LineReader(models / "formula.onnx", symbols=SYMBOLS)

    def views(self, parts):
        strips = [s for h in (26, 22, 28, 24) if (s := strip(parts, h))]
        outputs = self.model.read([s.pixels for s in strips], decoder=lambda x, **kw: x)
        return [_readings(x, s) for x, s in zip(outputs, strips, strict=True)]

    def chain(self, image, signs):
        crop = _line.prepare_equation(image)
        if crop is None:
            return None
        views = self.views([crop])
        for group in _votes([row[0] for row in views]):
            parts, score, low = max(group, key=lambda a: a[1])
            if len(group) < 2 or score < .93 or low < .5 or not _valid_chain(parts):
                continue
            # Every independently detected operator must survive in order.
            seen = iter(c for c in parts if c in SIGNS)
            if all(c in seen for c in signs):
                return latex([INDEX[c] for c in parts]), score
        return None

    def display(self, parts, entries, connectors):
        """Check each uncertain position against four complete readings."""
        views = self.views(parts)
        for i, current in enumerate(entries):
            answer, _ = current
            if answer and (answer[1] >= .9999 or (i in connectors and answer[0] in COMMANDS)):
                continue
            for group in _votes([row[i] for row in views]):
                symbols, score, low = max(group, key=lambda a: a[1])
                if len(group) < 2 or score < .92 or low < .70:
                    continue
                text = latex([INDEX[c] for c in symbols])
                if i in connectors:
                    if len(symbols) != 1 or symbols[0] not in SIGNS:
                        continue
                elif not _special._TERM.fullmatch(text) or any(c in SIGNS for c in symbols):
                    continue
                if (answer and text != answer[0] and answer[1] >= .93
                        and (len(group) < 3 or low < .95)):
                    continue
                if answer and text == answer[0]:
                    score = max(score, answer[1])
                entries[i] = (text, score), False
                break
