"""Look for small, displaced ink that whole-expression decoders can lose."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import _engine, _indices, _letters, _spatial, _special

LABELS = ("other", "prime", "star", "hat", "bar", "tilde")


def _runs(mask):
    return np.flatnonzero(np.diff(np.pad(mask, 1))).reshape(-1, 2).tolist()


def _tight(ink):
    box = _indices._box(ink > 80)
    if box:
        x, y, end, stop = box
        return ink[y:stop, x:end]


@lru_cache(maxsize=12)
def _render(kind):
    """Render the distinguishing part of each proposal without invoking TeX."""
    im = Image.new("L", (32, 32))
    pen = ImageDraw.Draw(im)
    if kind == "prime":
        pen.polygon([(0, 31), (19, 0), (31, 0), (8, 31)], fill=255)
    elif kind == "star":
        for segment in [(16, 0, 16, 31), (2, 8, 30, 24), (2, 24, 30, 8)]:
            pen.line(segment, fill=255, width=6)
    elif kind == "hat":
        pen.line([(0, 31), (16, 1), (31, 31)], fill=255, width=7)
    elif kind == "bar":
        im.paste(255, (0, 0, 32, 32))
    elif kind == "tilde":
        pen.line([(0, 25), (9, 4), (23, 26), (31, 4)], fill=255, width=8)
    elif kind == "equals":
        for y in (4, 27):
            pen.line((0, y, 31, y), fill=255, width=9)
    elif kind == "arrow":
        pen.line((0, 16, 31, 16), fill=255, width=7)
        pen.line([(20, 0), (31, 16), (20, 31)], fill=255, width=5)
    elif len(kind) == 1 and kind.isascii() and kind.isalnum():
        font = ImageFont.load_default(size=30)
        pen.text((1, 1), kind, fill=255, font=font, anchor="lt")
        im = im.crop(im.getbbox())
    else:
        raise ValueError(f"Unknown mark template: {kind}")
    pixels = np.asarray(im.resize((12, 12), Image.Resampling.BILINEAR), dtype=np.float32)
    return pixels / np.linalg.norm(pixels)


def similarity(ink, kind):
    image = Image.fromarray(ink).resize((12, 12), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32)
    return float((pixels * _render(kind)).sum() / max(1., np.linalg.norm(pixels)))


class MarkReader:
    def __init__(self, verifier):
        self.verifier = verifier
        self.special = _special.SpecialReader(Path(__file__).with_name("models"))
        self.model = None

    def _predict(self, ink):
        if self.model is None:
            self.model = _spatial.session(self.special.models / "marks.onnx")
            if self.model.get_modelmeta().custom_metadata_map.get("labels") != " ".join(LABELS):
                raise ValueError("Incompatible mark classifier")
        scores = self.model.run(None, {"ink": _engine.fit_glyph(ink)[None, None]})[0][0]
        return LABELS[scores.argmax()], float(scores.max())

    def _base(self, ink):
        (char, score), = self.special.classify([ink])
        (label, strength), = self.verifier._classify([(None, _engine.fit_glyph(ink))])
        if char.isalpha() and _special.tex(char) == label and max(strength, score) >= .78:
            return label, max(strength, score)
        if char.isalpha() and score >= .90 and strength < .8:
            return _special.tex(char), score
        if strength >= .97 and score < .85 and (label.isalpha() or _engine.SYMBOLS.get(label[1:], "").isalpha()):
            return label, strength
        return None

    def _index(self, ink):
        (label, score), = self.verifier.letters.read_many([ink])
        (other, strength), = self.verifier.indices.read_many([ink])
        if (label == other and label.isalnum() and len(label) <= 2 and
                (min(score, strength) >= .88 or max(score, strength) >= .95 and min(score, strength) >= .70)):
            return _letters.latex(label), max(score, strength)

    def _raised(self, pair, mark):
        h, w = mark.shape
        kind, score = self._predict(pair)
        if kind == "prime" and score >= .84 and .15 <= w/h <= 1.24:
            # The diagonal must slope up to the right. Reject a stem with
            # a detached dot, a printed 1, and very small scanning debris.
            mask = mark > 80
            if (mask.any(axis=1).all() and np.nonzero(mask[:(h+1)//2])[1].mean() >
                    np.nonzero(mask[h//2:])[1].mean() + .12*w and similarity(mark, kind) >= .62):
                return "'", score
        if .25 <= w/h <= 1.1 and similarity(mark, "prime") >= .70:
            (label, a), = self.verifier.indices.read_many([mark])
            (letter, b), = self.verifier.letters.read_many([mark])
            if label == letter == "'" and min(a, b) >= .98:
                return "'", min(a, b)
        if (kind == "star" and score >= .80 and .68 <= w/h <= 1.5
                and similarity(mark, kind) >= .65):
            return r"^{\ast}", score

    def _touching_star(self, ink):
        # A low-resolution star can share an antialiased edge with the
        # base. Keep only a stable base and a separately verified star.
        h, w = ink.shape
        kind, score = self._predict(ink)
        if kind != "star" or score < .60 or w < 1.05*h:
            return None
        candidates = []
        for cut in range(max(int(.52*w), w-int(.82*h)), min(int(.82*w), w-3)):
            mark = _tight(ink[:, cut:])
            if mark is None or not .30*h <= len(mark) <= .66*h:
                continue
            if (ink[int(.70*h):, cut:] > 80).any() or not .69 <= mark.shape[1]/len(mark) <= 1.32:
                continue
            match = similarity(mark, "star")
            if match < (.82 if score < .8 else .76):
                continue
            body = _tight(ink[:, :cut])
            if body is not None and (base := self._base(body)) and base[1] >= .92:
                candidates.append((base[0], min(base[1], score), match))
        if (len(candidates) >= 2 and len({c[0] for c in candidates}) == 1
                and (score >= .80 or max(c[2] for c in candidates) >= .85)):
            return candidates[0][0] + r"^{\ast}", max(c[1] for c in candidates)

    def _atom(self, ink):
        h, w = ink.shape
        if h < 10 or w > 2.8*h:
            return None
        columns = _runs((ink > 80).any(axis=0))
        if len(columns) == 1:
            rows = _runs((ink > 80).any(axis=1))
            if len(rows) == 2 and rows[0][1] <= .32*h and rows[1][0] < .50*h:
                mark = _tight(ink[:rows[0][1]])
                body = _tight(ink[rows[1][0]:])
                if mark is not None and body is not None and mark.shape[1] >= .4*w:
                    kind, score = self._predict(ink)
                    if kind in ("hat", "tilde", "bar") and score >= .8:
                        matches = {k: similarity(mark, k) for k in ("hat", "tilde", "bar")}
                        best = max(matches, key=matches.get)
                        # A two-row tilde can look like a solid bar at
                        # book resolution. Require nearly uniform ink.
                        if best == "bar" and matches[best] < .95:
                            return None
                        if (matches[best] >= .80 and (best == kind or
                                best != "bar" and matches[best] > matches[kind]+.18)):
                            base = self._base(body)
                            if base and base[0] not in ("i", "j"):
                                return "\\" + best + "{" + base[0] + "}", min(score, base[1])
            return self._touching_star(ink)
        if len(columns) == 3:
            # Distinct repeated prime strokes. Verify each independently.
            marks = [_tight(ink[:, x:e]) for x, e in columns[1:]]
            if all(p is not None and .20*h <= len(p) <= .56*h and similarity(p, "prime") >= .7
                   for p in marks) and not (ink[int(.62*h):, columns[1][0]:] > 80).any():
                if all(c == "'" and score >= .96 for c, score in self.verifier.indices.read_many(marks)):
                    body = _tight(ink[:, :columns[0][1]])
                    if body is not None and (base := self._base(body)):
                        return base[0]+"''", min(base[1], .96)
        if not 2 <= len(columns) <= 3:
            return None
        end, start = columns[-2][1], columns[-1][0]
        box = _indices._box(ink[:, :end] > 80)
        if not box:
            return None
        _, y, _, bottom = box
        height = bottom-y
        if height < .40*h or start-end > .46*height:
            return None
        tail = ink[:, start:]
        runs = _runs((tail > 80).any(axis=1))
        if 2 < len(runs) <= 4:
            # Keep detached dots with their stems on either side of the
            # baseline. A tall gap between the two levels must remain.
            split = max(range(1, len(runs)), key=lambda i: runs[i][0]-runs[i-1][1])
            runs = [(runs[0][0], runs[split-1][1]), (runs[split][0], runs[-1][1])]
        if not runs or len(runs) > 2 or (len(runs) == 1 and height < .54*h):
            return None
        top, stop = runs[0]
        if (top > y+.16*height or stop > y+.72*height or stop-top < max(4, .20*height)
                or tail.shape[1] > 1.4*height):
            return None
        mark = _tight(tail[top:stop])
        if mark is None:
            return None
        pair = ink[:bottom].copy()
        pair[stop:, start:] = 0
        raised = self._raised(pair, mark)
        if not raised and len(runs)==1:
            return None
        sub = None
        if len(runs) == 2:
            a, b = runs[1]
            if a < y+.38*height or b < bottom or b-a < .30*height or b-a > 1.1*height:
                return None
            lower = _tight(tail[a:b])
            if lower is None or not (sub := self._index(lower)):
                return None
            if not raised:
                upper = self._index(mark)
                if not upper:
                    return None
                raised = "^{" + upper[0] + "}", upper[1]
        parts = [_tight(ink[:, x:e]) for x, e in columns[:-1]]
        if any(p is None or p.shape[0] < .62*height for p in parts):
            return None
        bases = [self._base(p) for p in parts]
        if not all(bases) or (len(bases)==2 and min(b[1] for b in bases)<.92):
            return None
        text = _special._join([b[0] for b in bases]) + raised[0]
        if sub:
            text += "_{" + sub[0] + "}"
        return text, min(raised[1], sub[1] if sub else 1., *(b[1] for b in bases))

    def _parse(self, ink):
        columns = _runs((ink > 80).any(axis=0))
        h, w = ink.shape
        if not 1 <= len(columns) <= 8:
            return None
        if len(columns) <= 3 and (atom := self._atom(ink)):
            return atom
        for i, (x, e) in enumerate(columns[1:-1], 1):
            if min(x-columns[i-1][1], columns[i+1][0]-e) < .12*h or e-x < .40*h:
                continue
            sign = _tight(ink[:, x:e])
            if sign is None or sign.shape[0] > .62*h:
                continue
            (c, score), = self.special.classify([sign])
            if c not in "=→" or score < .90 or similarity(sign, "equals" if c=="=" else "arrow") < .69:
                continue
            sides = [_tight(ink[:, :x]), _tight(ink[:, e:])]
            if any(s is None or len(s)<.48*h for s in sides):
                return None
            atoms = [self._atom(s) for s in sides]
            if not any(atoms):
                return None
            for j, side in enumerate(sides):
                if not atoms[j] and len(_runs((side > 80).any(axis=0))) == 1:
                    (char, strength), = self.special.classify([side])
                    if char.isalnum() and strength >= .95:
                        atoms[j] = _special.tex(char), strength
            if all(atoms):
                op = "=" if c=="=" else r"\to"
                return _special._join([atoms[0][0], op, atoms[1][0]]), min(score, atoms[0][1], atoms[1][1])

    @staticmethod
    def _competing_power(ink, original, proposed):
        """Compare two renderings at the same measured position and scale."""
        if len(original) != 5 or original[1:3] != "^{" or original[-1] != "}":
            return False
        old = original[3]
        if not old.isascii() or not old.isalnum() or not proposed.startswith(original[0]):
            return False
        kind = {"'": "prime", r"^{\ast}": "star"}.get(proposed[1:])
        columns = _runs((ink > 80).any(axis=0))
        if not kind or len(columns) != 2:
            return False
        # The base and baseline are identical in both candidates. Only
        # the differently rendered script contributes to the difference.
        mark = _tight(ink[:, columns[1][0]:])
        return mark is not None and similarity(mark, old) > similarity(mark, kind)+.04

    def read(self, image, original=""):
        if (image is None or image.height < 10 or image.height > 180 or image.width > image.height*7
                or r"\math" in original or "^{-" in original):
            return None
        gray = ImageOps.autocontrast(image.convert("L"))
        if gray.getextrema()[0] == gray.getextrema()[1]:
            return None
        ink = _tight(255-np.asarray(gray))
        if ink is None or min(ink.shape)<7:
            return None
        h = len(ink)
        columns = _runs((ink > 80).any(axis=0))
        suffix = ""
        if len(columns) >= 2:
            x, e = columns[-1]
            y = int(np.flatnonzero((ink[:, x:] > 80).any(1))[0])
            if y >= .62*h and e-x <= .32*h and h-y <= .38*h:
                suffix = "," if h-y >= 1.38*(e-x) else "."
                ink = _tight(ink[:, :x])
                if ink is None:
                    return None
        found = self._parse(ink)
        if not found:
            return None
        text, score = found
        if self._competing_power(ink, original.rstrip(".,"), text):
            return None
        # A local hypothesis cannot silently drop another term or delimiter.
        if (any(original.count(c)>text.count(c) for c in "()[]+=_") or
                (original.endswith((".", ",")) and suffix != original[-1])):
            return None
        return text + suffix, score
