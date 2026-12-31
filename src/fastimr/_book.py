"""Fit a small print-specific reader to reviewed, column-separated notation."""

from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from . import _engine, _letters, _marks, _special


_GREEK = "|".join(sorted(_letters.GREEK.values(), key=len, reverse=True))
_BASE = rf"(?:[a-zA-Z]|\\(?:{_GREEK})|\\mathfrak\{{[a-zA-Z]\}})"
_INDEX = r"_\{[0-9]\}"
_SIGN = r"(?:[=+<>]|\\[gl]eq)"
_TOKEN = re.compile(rf"{_BASE}|{_INDEX}|{_SIGN}|[()'.,;]")
_ATOM = rf"{_BASE}'{{0,2}}(?:{_INDEX})?"
_EXPRESSION = rf"{_ATOM}(?:{_SIGN}{_ATOM})*"
_LIST = rf"{_EXPRESSION}(?:,{_EXPRESSION})*"
_SPAN = re.compile(rf"(?:(?:\\[gl]eq)?{_LIST}|\({_LIST}\))[.,;]?")
_OPERATORS = "()=+<>≤≥"
_LEVELS = (110, 75, 125, 145, 160)


def _parts(image, threshold):
    """Keep the original box of each column run for baseline checks."""
    if not (10 <= image.height <= 180 and 6 <= image.width <= 10*image.height):
        return []
    gray = ImageOps.autocontrast(image.convert("L"))
    ink = 255 - np.asarray(gray)
    mask = ink > threshold
    runs = _marks._runs(mask.any(axis=0))
    if not 2 <= len(runs) <= 24:
        return []
    result = []
    for x, end in runs:
        rows = np.flatnonzero(mask[:, x:end].any(axis=1))
        y, stop = int(rows[0]), int(rows[-1]+1)
        result.append(((x, y, end, stop), ink[y:stop, x:end]))
    return result


def _feature(ink):
    # Compare both the original aspect ratio and a stretched view. A single
    # pixel of extra ink can change the width of a printed 1 considerably.
    square = Image.fromarray(ink).resize((16, 16), Image.Resampling.BILINEAR)
    vector = np.r_[_engine.fit_glyph(ink).ravel(), np.asarray(square).ravel()/255]
    return vector / max(np.linalg.norm(vector), 1e-8)


def _semicolon(ink):
    # A detached dot above the comma distinguishes a semicolon from a
    # lowered digit or a narrow letter.
    h, w = ink.shape
    runs = _marks._runs((ink > 100).any(axis=1))
    return (len(runs) == 2 and runs[0][1] <= .36*h and runs[1][0] >= .40*h
            and runs[1][1]-runs[1][0] >= 1.3*w)


def _layout(tokens, parts):
    """Require a complete span. Do not turn adjacent text into a formula."""
    text = "".join(tokens)
    if not _SPAN.fullmatch(text) or not ("_" in text or "'" in text or re.search(_SIGN, text)):
        return False
    top = min(box[1] for box, _ in parts)
    height = max(box[3] for box, _ in parts) - top
    if height < 10:
        return False
    for token, ((x, y, right, bottom), ink) in zip(tokens, parts, strict=True):
        if token.startswith("_"):
            if (not .28*h <= bottom-y <= 1.15*h or y < start+.20*h or bottom < base
                    or (bottom == base and y < start+.35*h) or x-last > .50*height):
                return False
        elif token == "'":
            if (y > start+.20*h or bottom > start+.55*h or x-last > .45*height
                    or _marks.similarity(ink, "prime") < .68):
                return False
        elif token in (".", ","):
            if y < top+.49*height or bottom-y > .45*height or right-x > .29*height:
                return False
        elif re.fullmatch(_BASE, token):
            start, base, h = y, bottom, bottom-y
            if h < .35*height or bottom < top+.55*height:
                return False
        last = right
    return True


class BookReader:
    """Learn glyphs from reviewed (Pillow crop, LaTeX) pairs for one book.

    Supply examples from other pages only. This reader abstains on unfamiliar
    symbols, joined ink and unsupported layouts. Scores are visual similarities.
    """

    def __init__(self, examples):
        features, labels = [], []
        for image, text in examples:
            if len(text) > 512:
                raise ValueError("Book reference is too long")
            tokens = _TOKEN.findall("".join(text.split()))
            if len(tokens) > 24 or "".join(tokens) != "".join(text.split()):
                raise ValueError(f"Unsupported book notation: {text}")
            for level in _LEVELS:
                parts = _parts(image, level)
                if len(parts) == len(tokens) and _layout(tokens, parts):
                    break
            else:
                raise ValueError(f"Cannot align reviewed glyphs: {text}")
            for token, (_, ink) in zip(tokens, parts, strict=True):
                if re.fullmatch(_BASE, token) or token.startswith("_"):
                    features.append(_feature(ink))
                    labels.append(token)
            if len(labels) > 512:
                raise ValueError("Too many references for one book")
        if len(set(labels)) < 2:
            raise ValueError("Book profiles require at least two classes")
        self.labels, ids = np.unique(labels, return_inverse=True)
        self.samples = np.stack(features)
        self.ids = ids
        # Regularized least squares on a polynomial kernel. Fit in sample
        # space because reviewed books typically have very few examples.
        kernel = (self.samples @ self.samples.T)**4
        self.weights = np.linalg.solve(kernel + .12*np.eye(len(ids)), np.eye(len(self.labels))[ids])
        self.special = _special.SpecialReader(Path(__file__).with_name("models"))

    def _match(self, scores, similarities):
        first, second = scores.argsort()[-2:][::-1]
        strength = float(similarities[self.ids == first].max())
        # Both the learned classifier and the nearest observed print must
        # prefer this label by a margin. Reject unfamiliar glyphs as well.
        if (strength >= .865 and scores[first] >= .32 and scores[first]-scores[second] >= .18
                and strength - similarities[self.ids != first].max() >= .025):
            return str(self.labels[first]), strength

    def _read(self, parts):
        if not parts:
            return None
        images = [ink for _, ink in parts]
        operators = self.special.operators(images)
        similarity = np.stack([_feature(ink) for ink in images]) @ self.samples.T
        scores = similarity**4 @ self.weights
        top = min(box[1] for box, _ in parts)
        height = max(box[3] for box, _ in parts) - top
        tokens, strengths = [], []
        for i, ((x, y, end, stop), ink) in enumerate(parts):
            sign, strength = operators[i]
            w, h = end-x, stop-y
            if sign in _OPERATORS and strength >= .92 and max(w, h) >= .58*height:
                token = _special.tex(sign)
            elif (i == len(parts)-1 and h > .50*height and w <= .25*height
                  and y >= top+.20*height and _semicolon(ink)):
                token, strength = ";", 1.
            elif (stop <= top+.48*height and .16*height <= h <= .43*height
                  and .24 <= w/h <= 1.05):
                token, strength = "'", 1.
            else:
                match = self._match(scores[i], similarity[i])
                # A prime above a lowercase letter can make the subscript
                # look small relative to the whole span. Check ink first.
                if (match and match[0].startswith("_") and match[1] >= .94
                        and tokens and (tokens[-1] == "'" or re.fullmatch(_BASE, tokens[-1]))):
                    token, strength = match
                elif h <= .38*height and w <= .29*height and y >= top+.49*height:
                    token = "," if h >= 1.38*w and h >= .21*height else "."
                    strength = 1.
                elif match:
                    token, strength = match
                else:
                    return None
            tokens.append(token)
            strengths.append(strength)
        if _layout(tokens, parts):
            return _special._join(tokens), min(1., min(strengths))

    def recognize(self, image):
        """Return (LaTeX, similarity) only when multiple ink thresholds agree."""
        found = [answer for t in _LEVELS
                 if (answer := self._read(_parts(image, t)))]
        if len(found) >= 2 and len({text for text, _ in found}) == 1:
            return found[0][0], sorted(score for _, score in found)[-2]
