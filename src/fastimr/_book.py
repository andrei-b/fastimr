"""Fit a book-specific classifier from reviewed mathematical type."""

import re

import numpy as np
from PIL import Image

from . import _engine, _notation, _print, _print_segments


_TOKEN = re.compile(r"\\math(?:bb|cal|frak)\{[a-zA-Z]\}|\\[a-zA-Z]+|\\[{}#]|[^\s]")
_GLYPHS = set(_print.LABELS) - {_notation.OTHER}
_MARKS = set(_notation.PUNCT) | set(_notation.OPEN) | _notation.CLOSE | {"'", "!"}


def _tokens(text):
    """Expand only the supported LaTeX grammar, keeping explicit script roles."""
    labels, roles, stack = [], [], [""]
    # Remember which scripts have already been assigned to each base.
    used = [set()]
    if not isinstance(text, str) or len(text) > 512:
        raise ValueError("Book reference is too long")
    text = re.sub(r"\\mathrm\{(" + _notation.ROMAN.pattern + r")\}", r"\1", text)
    text = text.replace(r"^{\prime}", "'")
    tokens = iter(_TOKEN.findall(text))
    for label in tokens:
        if label in ("_", "^"):
            if (not labels or len(stack) >= 3 or label in used[-1]
                    or (len(stack) > 1 and (label != "_" or roles[-1] != stack[-1]))
                    or next(tokens, None) != "{"):
                break
            used[-1].add(label)
            used.append(set())
            stack.append(stack[-1]+label)
            continue
        if label == "}":
            if len(stack) == 1 or not roles or not roles[-1].startswith(stack[-1]):
                break
            stack.pop()
            used.pop()
            continue
        used[-1].clear()
        if label in (r"\ldots", r"\cdots"):
            labels.extend(["."]*3)
            roles.extend([stack[-1]]*3)
            continue
        if label.startswith("\\") and label[1:] in _notation.FUNCTIONS:
            labels.extend(label[1:])
            roles.extend([stack[-1]]*(len(label)-1))
            continue
        if label == r"\to":
            label = r"\rightarrow"
        if label not in _GLYPHS:
            break
        labels.append(label)
        roles.append(stack[-1])
    else:
        if len(stack) == 1 and 1 <= len(labels) <= 40:
            return labels, roles
    raise ValueError(f"Unsupported book notation: {text}")


def _align(image, text):
    labels, target = _tokens(text)
    ink = _print_segments._normalize(image)
    if ink is not None:
        if len(labels) == 1 and labels[0] not in _MARKS and labels[0] not in _notation.SIGNS:
            rows, cols = np.nonzero(ink > 80)
            if (len(rows) and max(rows)-min(rows) >= 5
                    and len(_print_segments._runs((ink > 80).any(axis=0))) == 1):
                yield labels[0], "", ink[min(rows):max(rows)+1, min(cols):max(cols)+1]
                return
        views = _print_segments._views(ink)
        for boxes in sorted(views, key=lambda v: -len(views[v])):
            if len(boxes) != len(labels):
                continue
            top = min(box[1] for box in boxes)
            height = max(box[3] for box in boxes)-top
            if _notation.roles(labels, boxes, top, height) != target:
                continue
            if not _notation.compose(labels, target, boxes, top, height):
                continue
            for label, role, (x, y, end, stop) in zip(labels, target, boxes, strict=True):
                yield label, role, ink[y:stop, x:end]
            return
    raise ValueError(f"Cannot align reviewed glyphs: {text}")


def _small(ink):
    """Render a second scan pitch without changing the script assignment."""
    height, width = ink.shape
    if height < 14 or width < 4:
        return None
    scale = max(.42, 8/height)
    small = Image.fromarray(ink).resize(
        (max(2, round(scale*width)), round(scale*height)), Image.Resampling.LANCZOS)
    bounds = small.point(lambda pixel: 255 if pixel > 74 else 0).getbbox()
    if bounds:
        return np.asarray(small.crop(bounds))


def _partial(ink):
    """Simulate a descender cut by the bottom of the selection."""
    if len(ink) < 9 or ink.shape[1] < 4:
        return
    for fraction in (.70, .79, .88):
        partial = ink[:round(len(ink)*fraction)]
        rows, cols = np.nonzero(partial > 68)
        if len(rows) and rows.max() == len(partial)-1:
            yield partial[rows.min():, cols.min():cols.max()+1]


def _feature(ink, features):
    """Combine the frozen feature map with the actual print at two aspect ratios."""
    square = Image.fromarray(ink).resize((16, 16), Image.Resampling.BILINEAR)
    pixels = np.r_[_engine.fit_glyph(ink).ravel(), np.asarray(square, np.float32).ravel()/255]
    return np.r_[pixels/max(np.linalg.norm(pixels), 1e-8),
                 features/max(np.linalg.norm(features), 1e-8)] * np.float32(2**-.5)


class BookReader:
    """Learn a glyph classifier from reviewed (Pillow crop, LaTeX) pairs.

    Use references from other pages of the same book. The fitter operates
    in memory and leaves the shared print model unchanged.
    """

    def __init__(self, examples):
        labels, inks = [], []
        self.roles = set()
        for image, text in examples:
            for label, role, ink in _align(image, text):
                if label in _MARKS:
                    continue
                labels.append(label)
                inks.append(ink)
                self.roles.add(role)
            if len(labels) > 512:
                raise ValueError("Too many references for one book")
        if len(set(labels)) < 2:
            raise ValueError("Book profiles require at least two classes")
        for label, ink in zip(labels.copy(), inks.copy(), strict=True):
            reduced = _small(ink)
            if reduced is not None:
                labels.append(label)
                inks.append(reduced)
        self.reader = _print.PrintReader()
        _, features = self.reader.model.predict(inks)
        self.samples = np.stack([_feature(ink, feat) for ink, feat in zip(inks, features, strict=True)])
        self.labels, self.ids = np.unique(labels, return_inverse=True)
        self.classes = [_print.LABELS.index(label) for label in self.labels]
        kernel = (self.samples @ self.samples.T)**6
        targets = np.eye(len(self.labels))[self.ids]
        self.weights = np.linalg.solve(kernel + .12*np.eye(len(labels)), targets)

        # Do not train the main fit on partial glyphs. At a crop edge,
        # compare against clipped examples from this book as well.
        partials = [(idx, part) for idx, ink in zip(self.ids, inks, strict=True)
                    if self.labels[idx] in _notation._DESCENDERS for part in _partial(ink)]
        self.partial = None
        if partials:
            ids, parts = zip(*partials)
            _, features = self.reader.model.predict(parts)
            self.partial = np.stack([_feature(part, feat) for part, feat in zip(parts, features, strict=True)])
            self.partial_ids = np.asarray(ids)

    def _edge_match(self, vector, full):
        similarity = self.partial @ vector
        index = similarity.argmax()
        strength = float(similarity[index])
        label = self.partial_ids[index]
        rival = max(full[self.ids != label].max(),
                    similarity[self.partial_ids != label].max(initial=0.))
        if strength >= .87 and strength >= rival+.065:
            return str(self.labels[label]), min(1., strength)

    def _adapt(self, ink, data):
        if not data:
            return {}
        vectors = np.stack([_feature(ink[y:b, x:r], feat) for (x, y, r, b), (_, feat) in data.items()])
        similarity = vectors @ self.samples.T
        scores = similarity**6 @ self.weights
        matches = {}
        for box, row, sims, vector in zip(data, scores, similarity, vectors, strict=True):
            first, second = row.argsort()[-2:][::-1]
            strength = float(sims[self.ids == first].max())
            margin = strength - sims[self.ids != first].max()
            # Small indices lose edge pixels even on an otherwise sharp
            # page. Let a distinctly clearer classifier margin compensate
            # only if the shared network also sees that shape.
            normal = strength >= .855 and row[first] >= .25 and row[first]-row[second] >= .16 and margin >= .025
            small = (box[3]-box[1] <= min(18, .6*len(ink)) and strength >= .82 and margin >= .065
                     and row[first] >= .45 and row[first]-row[second] >= .3
                     and data[box][0][self.classes[first]] >= .04)
            if normal or small:
                matches[box] = str(self.labels[first]), min(1., strength)
            elif (self.partial is not None and box[3] == len(ink)
                  and box[1] >= .32*len(ink) and box[2]-box[0] <= .65*len(ink)):
                match = self._edge_match(vector, sims)
                if match:
                    matches[box] = match
        return matches

    def _supports(self, labels, levels, strengths, matched):
        # A single familiar digit or sign is insufficient evidence for the
        # whole formula. Count letters and numbers, including scripts.
        content = [i for i, c in enumerate(labels) if c not in _MARKS and c not in _notation.SIGNS]
        support = [i for i in content if i in matched]
        if len(support) < max(2, len(content)/2):
            return False
        if not any(not levels[i] for i in support):
            return False
        return all(i in matched or strengths[i] >= .87 for i in content)

    def recognize(self, image):
        """Return (LaTeX, similarity) only for spans supported by this book."""
        return self.reader.read(image, book=self)
