"""Small printed superscripts and subscripts in scanned text."""
from pathlib import Path
import re
import string

import numpy as np
from PIL import Image

SYMBOLS = " " + string.ascii_letters + string.digits + "'*-"


def fit(ink):
    h, w = ink.shape
    scale = min(28/w, 16/h)
    w, h = max(1, round(w*scale)), max(1, round(h*scale))
    pixels = np.zeros((20, 32), dtype=np.float32)
    y, x = (20-h)//2, (32-w)//2
    im = Image.fromarray(ink).resize((w, h), Image.Resampling.BILINEAR)
    pixels[y:y+h, x:x+w] = np.asarray(im)/255
    return pixels


def _box(mask):
    rows, cols = np.nonzero(mask)
    if len(cols) < 3:
        return None
    return (int(cols.min()), int(rows.min()), int(cols.max()+1), int(rows.max()+1))


def split_mark(ink, parts, stop, base):
    """Keep the ink of an entire index together, even across a detached dot."""
    if not parts or len(parts) > 5:
        return None
    (x, y, w, h), _ = parts[0]
    if x > .12*h or h < .52*len(ink) or w < .18*h:
        return None
    cut = x+w
    tail = ink[:, cut:]
    mask = tail > 65
    if stop:
        # A stop can sit just below a superscript or beside a subscript.
        # Require a clear gap and preserve the sequence reader's punctuation.
        for axis in (0, 1):
            projection = mask.any(axis=axis)
            edges = np.flatnonzero(np.diff(np.pad(projection, 1)))
            if len(edges) < 4:
                continue
            start = edges[-2]
            box = _box(mask[start:] if axis else mask[:, start:])
            if not box:
                continue
            left, top, right, end = box
            if ((top + (start if axis else 0)) >= y+.52*h
                    and end-top <= .46*h and right-left <= .32*h
                    and (end-top >= 1.3*(right-left)) == (stop == ",")):
                mask = mask[:start] if axis else mask[:, :start]
                break
        else:
            return None
    bounds = _box(mask)
    if not bounds:
        return None
    l, t, r, b = bounds
    if (l > .50*h or r-l > 1.6*h or not .23*h <= b-t <= .84*h
            or min(r-l, b-t) < 2):
        return None
    if b < y+.72*h and t <= y+.20*h:
        role = "^"
    elif t > y+.28*h and b >= y+.95*h:
        role = "_"
    elif (base in "gjpqy" and len(parts) >= 3 and t > y+.13*h and b >= y+.86*h
          and parts[1][0][1] > y+.35*h and r-l > b-t):
        # A descender can extend below both letters in a subscript.
        role = "_"
    else:
        return None
    return role, tail[t:b, l:r]


# Allow the sequence decoder to place a second letter outside the braces.
CANDIDATE = re.compile(r"([a-zA-Z])(?:([_^])\{([a-zA-Z0-9])\}([a-zA-Z]?)|('))?([.,]?)")


def _minus_digit(ink):
    mask = ink > 65
    h, w = mask.shape
    gaps = np.flatnonzero(~mask.any(axis=0))
    if not len(gaps) or gaps[0] < .35*w:
        return False
    rows = np.flatnonzero(mask[:, :gaps[0]].any(axis=1))
    return len(rows) <= .34*h and .22*h <= rows.mean() <= .78*h


class MarkClassifier:
    def __init__(self, filename, symbols):
        self.filename = filename
        self.symbols = symbols
        self.model = None

    def read_many(self, crops):
        if self.model is None:
            from ._spatial import session
            model = session(Path(__file__).with_name("models") / self.filename)
            if model.get_modelmeta().custom_metadata_map.get("symbols") != self.symbols:
                raise ValueError("Incompatible index alphabet")
            self.model = model
        pixels = np.stack([fit(crop) for crop in crops])[:, None]
        scores, = self.model.run(None, {"ink": pixels})
        return [("".join(self.symbols[i] for i in item.argmax(axis=1)).rstrip(),
                 float(item.max(axis=1).min())) for item in scores]


class IndexReader(MarkClassifier):
    def __init__(self):
        super().__init__("indices.onnx", SYMBOLS)

    def _read(self, ink):
        return self.read_many([ink])[0]

    def check(self, ink, parts, match, confidence, classify):
        base, position, index, extra, prime, stop = match.groups()
        mark = split_mark(ink, parts, stop, base)
        if not mark:
            return None
        role, pixels = mark
        if role != (position or "^"):
            return None
        label, score = self._read(pixels)
        if score < .54:
            return None
        body, strength = classify(parts[:1])[0]
        styled = body.startswith("\\math") and body[-2] == base
        if body != base and not styled:
            return None
        h, w = pixels.shape
        height = parts[0][0][3]
        if prime:
            # A dot above the stem distinguishes an i or j from a prime.
            if (label in ("i", "j") and min(score, strength) >= .95
                    and h > .4*height and not (pixels > 65).any(axis=1).all()):
                return base + "^{" + label + "}" + stop, min(score, strength)
            return None
        if label == index and not extra:
            if styled and index.isdigit() and strength >= .92 and confidence >= .65:
                return body + role + "{" + index + "}" + stop, min(strength, confidence)
            if body == base and confidence < .80 and strength >= .90 and score >= .86:
                return match[0], min(strength, score)
            return None
        # Never change both alphabet and index together. For a missed minus
        # require a horizontal stroke separated from the following digit.
        if (re.fullmatch("-[0-9]", label) and not extra and confidence >= .60
                and strength >= .50 and score >= .94 and _minus_digit(pixels)):
            return base + role + "{" + label + "}" + stop, min(confidence, score)
        if (label == "*" and not extra and not styled and role == "^"
                and score >= .90 and strength >= .90 and .72*h <= w <= 1.3*h):
            # A printed asterisk has a central stroke down to the bottom.
            # A five-pointed star or multiplication sign has two lower arms.
            middle = (pixels > 65)[:, w//3:w-w//3]
            if middle.mean(axis=0).max() >= .90:
                return base + r"^{\ast}" + stop, min(strength, score)
        if styled or not position or confidence >= .95 or score < .92:
            return None
        if label == "'" and role == "^" and not extra and strength >= .90 and h < .52*height:
            return base + "'" + stop, min(strength, score)
        if (len(label) == 2 and label.isalpha() and w >= h and strength >= .70
                and (not extra or extra == label[1])):
            return base + role + "{" + label + "}" + stop, min(strength, score)
        return None
