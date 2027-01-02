"""Fit a book-specific classifier from reviewed mathematical type."""

import re

import numpy as np
from PIL import Image

from . import _engine, _notation, _print, _print_segments
from ._book_layers import BookLayers
from ._proportions import Proportions


_TOKEN = re.compile(r"\\math(?:bb|cal|frak)\{[a-zA-Z]\}|\\[a-zA-Z]+|\\[{}#]|[^\s]")
_GLYPHS = set(_print.LABELS) - {_notation.OTHER}
_MARKS = _notation.PUNCT | set(_notation.OPEN) | _notation.CLOSE | _notation.PRIMES | {"!"}


def _lost_function(adapted, shared):
    """Check for a damaged function name between otherwise identical tokens."""
    old, new = _TOKEN.findall(adapted), _TOKEN.findall(shared)
    if old == new:
        return False
    for i, token in enumerate(new):
        if not token.startswith("\\") or token[1:] not in _notation.FUNCTIONS:
            continue
        end = len(old) - len(new) + i + 1
        if (2 <= end-i <= len(token) and new[:i] == old[:i] and new[i+1:] == old[end:]
                and all(c.isdigit() or _notation._letter(c) or c == r"\infty" for c in old[i:end])):
            return True
    return False


def _tokens(text):
    """Expand only the supported LaTeX grammar, keeping explicit script roles."""
    labels, roles, stack = [], [], [""]
    # Remember which scripts have already been assigned to each base.
    used = [set()]
    if not isinstance(text, str) or len(text) > 512:
        raise ValueError("Book reference is too long")
    text = re.sub(r"\\mathrm\{(" + _notation.ROMAN.pattern + r")\}", r"\1", text)
    text = re.sub(r"\\operatorname\{(" + "|".join(sorted(_notation._OPERATOR_NAMES)) + r")\}", r"\1", text)
    text = text.replace(r"^{\prime}", "'").replace(r"\|", "||")
    tokens = iter(_TOKEN.findall(text))
    for label in tokens:
        if label in ("_", "^"):
            if (not labels or len(stack) >= 3 or label in used[-1]
                    or (len(stack) > 1 and (roles[-1] != stack[-1] or label == "^" and stack[-1] != "^"))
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


def _layout(image, text):
    labels, target = _tokens(text)
    ink = _print_segments._normalize(image)
    if ink is not None:
        if len(labels) == 1 and labels[0] not in _MARKS and labels[0] not in _notation.SIGNS:
            rows, cols = np.nonzero(ink > 80)
            if (len(rows) and max(rows)-min(rows) >= 5
                    and len(_print_segments._runs((ink > 80).any(axis=0))) == 1):
                box = (min(cols), min(rows), max(cols)+1, max(rows)+1)
                return labels, target, (box,), ink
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
            return labels, target, boxes, ink
    raise ValueError(f"Cannot align reviewed glyphs: {text}")


def _align(image, text):
    labels, roles, boxes, ink = _layout(image, text)
    for label, role, (x, y, end, stop) in zip(labels, roles, boxes, strict=True):
        yield label, role, ink[y:stop, x:end]


def _small(ink, scale=.42):
    """Render a second scan pitch without changing the script assignment."""
    height, width = ink.shape
    if height < 14 or width < 4:
        return None
    scale = max(scale, 8/height)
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


def _feature(ink, features, fitted=None):
    """Combine the frozen feature map with the actual print at two aspect ratios."""
    square = Image.fromarray(ink).resize((16, 16), Image.Resampling.BILINEAR)
    fitted = _engine.fit_glyph(ink) if fitted is None else fitted
    pixels = np.r_[fitted.ravel(), np.asarray(square, np.float32).ravel()/255]
    return np.r_[pixels/max(np.linalg.norm(pixels), 1e-8),
                 features/max(np.linalg.norm(features), 1e-8)] * np.float32(2**-.5)


class BookReader:
    """Learn a glyph classifier from reviewed (Pillow crop, LaTeX) pairs.

    Use references from other pages of the same book. The fitter operates
    in memory and leaves the shared print model unchanged. The proportions
    dictionary describes observed letters, digits and script placement.
    Set use_proportions=False to disable size estimates. The layers
    option selects "input", "output", "both" or "off". Small profiles
    use the visual matches alone. See adaptation for the active layers.
    """

    def __init__(self, examples, *, use_proportions=True, layers="both"):
        labels, inks, layouts, normal = [], [], [], []
        self.roles = set()
        seen = set()
        for image, text in examples:
            chars, roles, boxes, pixels = _layout(image, text)
            # Only original crops supply measurements. Neither resampling
            # nor repeating the same review should increase the evidence.
            if use_proportions:
                key = pixels.shape, pixels.tobytes()
                if key not in seen:
                    layouts.append((chars, roles, boxes))
                    seen.add(key)
            for label, role, (x, y, end, stop) in zip(chars, roles, boxes, strict=True):
                if label in _MARKS:
                    continue
                labels.append(label)
                inks.append(pixels[y:stop, x:end])
                normal.append(not role)
                self.roles.add(role)
            if len(labels) > 512:
                raise ValueError("Too many references for one book")
        if len(set(labels)) < 2:
            raise ValueError("Book profiles require at least two classes")
        self._layout = Proportions(layouts) if layouts else None
        self.proportions = self._layout.summary if self._layout else {}
        scale = self._layout.scale if self._layout else None
        # A resized copy or a duplicate review is not an independent vote.
        original_count = len(inks)
        self._originals = list({(ink.shape, ink.tobytes()): i for i, ink in enumerate(inks)}.values())
        for label, ink, full in zip(labels.copy(), inks.copy(), normal, strict=True):
            reduced = _small(ink)
            if reduced is not None:
                labels.append(label)
                inks.append(reduced)
                if full and scale and round(len(ink)*scale) >= len(reduced)+3:
                    script = _small(ink, scale)
                    if script is not None:
                        labels.append(label)
                        inks.append(script)
        self.reader = _print.PrintReader()
        pixels = np.stack([_engine.fit_glyph(ink) for ink in inks])
        probabilities, features = self.reader.model.predict_pixels(pixels)
        self._layers = BookLayers(layers, pixels, labels, original_count, probabilities, features)
        self.adaptation = self._layers.summary
        self.samples = np.stack([_feature(ink, feat, fitted)
                                 for ink, feat, fitted in zip(inks, features, pixels, strict=True)])
        self._pixels = self.samples.shape[1]-features.shape[1]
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

    def _consistent_ink(self, ink, features, label):
        """Check a badly broken letter against the book's actual strokes."""
        # The pixel and network halves of _feature have equal squared norm.
        # A change in letter shape requires a clear pixel margin as well as
        # agreement with the fitted classifier, even at a different pitch.
        vector = _feature(ink, features)[:self._pixels]
        similarity = 2*(self.samples[:, :self._pixels] @ vector)
        same = self.labels[self.ids] == label
        best = similarity[same].max(initial=0.)
        if best < .92 or best < similarity[~same].max(initial=0.)+.065:
            return False
        return np.count_nonzero((same & (similarity >= .85))[self._originals]) >= 3

    def _edge_match(self, vector, full, shared=None):
        similarity = self.partial @ vector
        index = similarity.argmax()
        strength = float(similarity[index])
        label = self.partial_ids[index]
        rival = max(full[self.ids != label].max(),
                    similarity[self.partial_ids != label].max(initial=0.))
        if strength >= .87 and strength >= rival+.065:
            return str(self.labels[label]), min(1., strength)
        # A clipped j can have almost the same silhouette as an intact
        # i. Pass a weaker match on for the base and script-size check
        # only if the independent network also sees this descender.
        if (shared is not None and strength >= .79 and strength >= rival+.025
                and shared[self.classes[label]] >= .14
                and strength >= similarity[self.partial_ids != label].max(initial=0.)+.12):
            return str(self.labels[label]), strength

    def _adapt(self, ink, data, uncertain=None, *, digits=None):
        if not data:
            return {}
        vectors = np.stack([_feature(ink[y:b, x:r], feat) for (x, y, r, b), (_, feat) in data.items()])
        similarity = vectors @ self.samples.T
        scores = similarity**6 @ self.weights
        matches = {}
        evidence = {}
        for box, row, sims, vector in zip(data, scores, similarity, vectors, strict=True):
            first, second = row.argsort()[-2:][::-1]
            strength = float(sims[self.ids == first].max())
            margin = strength - sims[self.ids != first].max()
            evidence[box] = str(self.labels[first]), strength, margin, row[first], row[first]-row[second]
            # Small indices lose edge pixels even on an otherwise sharp
            # page. Let a distinctly clearer classifier margin compensate
            # only if the shared network also sees that shape.
            normal = strength >= .855 and row[first] >= .25 and row[first]-row[second] >= .16 and margin >= .025
            small = (box[3]-box[1] <= min(18, .6*len(ink)) and strength >= .82 and margin >= .065
                     and row[first] >= .45 and row[first]-row[second] >= .3
                     and data[box][0][self.classes[first]] >= .04)
            if normal or small:
                matches[box] = str(self.labels[first]), min(1., strength)
                continue
            if (uncertain is not None and strength >= .76 and margin >= .06
                    and row[first] >= .30 and row[first]-row[second] >= .15):
                probabilities = data[box][0]
                shared = probabilities[self.classes[first]]
                label = str(self.labels[first])
                # Pass weak matches to the size check only. An agreed
                # base can support a clearer index. For a small digit
                # with a filled-in counter, both views must see a digit.
                confirmed = shared >= .98 and margin >= .10
                digit = (label.isdigit() and _print.LABELS[probabilities.argmax()].isdigit()
                         and strength >= .84 and margin >= .08 and row[first] >= .40)
                # Only a figure supported by its measured script position
                # may use a closer vote between two different numbers.
                if digit or (row[first]-row[second] >= .20 and (
                        confirmed or strength >= .79 and shared >= .65
                        or strength >= .82 and shared >= .04 and margin >= .10)):
                    uncertain[box] = label, strength
            if (self.partial is not None and box[3] == len(ink)
                  and box[1] >= .32*len(ink) and box[2]-box[0] <= .65*len(ink)):
                match = self._edge_match(vector, sims)
                if match:
                    matches[box] = match
                elif uncertain is not None and self._layout:
                    possible = self._edge_match(vector, sims, data[box][0])
                    if possible:
                        uncertain[box] = possible
        self._layers.refine(self.reader.model, ink, data, matches, evidence, digits=digits)
        return matches

    def _confirm_pairs(self, labels, strengths, boxes, matched, uncertain):
        """Require two independent glyph votes and the right print size."""
        confirmed = set()
        for i in range(len(boxes)-1 if self._layout else 0):
            j = i+1
            if i in matched and j in matched:
                continue
            first = (labels[i], strengths[i]) if i in matched else uncertain.get(boxes[i])
            last = (labels[j], strengths[j]) if j in matched else uncertain.get(boxes[j])
            if not first or not last or labels[i] != first[0] or not _notation._letter(labels[i]):
                continue
            if (i not in matched and first[1] < .79) or (last[0].isdigit() and last[0] != labels[j]
                                                         and labels[j].isdigit()):
                # Weaker evidence requires a measured shape pair, not
                # just a size estimated from the book's overall scale.
                if i not in matched and j not in matched:
                    continue
                if not self._layout.match(first[0], last[0], boxes[i], boxes[j]):
                    continue
            if last[0] != labels[j] and (i not in matched or strengths[j] >= .90
                                        or labels[j] in _notation.SIGNS
                                        or labels[j] in _MARKS and labels[j] != "?"):
                continue
            if self._layout.script_size(first[0], last[0], boxes[i], boxes[j]):
                if last[0] != labels[j]:
                    labels[j], strengths[j] = last
                confirmed.update((i, j))
        matched.update(confirmed)
        # In a short comparison a loop and its descender may be read
        # as p or rho. Require a second matched operand, the same full
        # letter height as its numeral and an unambiguous relation.
        if (len(labels) in (3, 4) and (len(labels) == 3 or labels[-1] in _notation.PUNCT)
                and labels[1] in _notation._RELATIONS and strengths[1] >= .95):
            for i, j in ((0, 2), (2, 0)):
                guess = uncertain.get(boxes[i])
                if (not guess or j not in matched or not labels[j].isdigit() or i in matched
                        or guess[0] not in _notation._DESCENDERS or labels[i] not in _notation._DESCENDERS
                        or guess[1] < .82 or strengths[i] >= .85):
                    continue
                _, t, _, b = boxes[j]
                _, y, _, end = boxes[i]
                if .85 <= (end-y)/(b-t) <= 1.15 and .12 <= (end-b)/(b-t) <= .40:
                    labels[i], strengths[i] = guess
                    matched.add(i)

    def _supports(self, labels, levels, strengths, matched, measured=()):
        # A single familiar digit or sign is insufficient evidence for the
        # whole formula. Count letters and numbers, including scripts.
        content = [i for i, c in enumerate(labels) if c not in _MARKS and c not in _notation.SIGNS
                   and c not in ("|", r"\|")]
        support = [i for i in content if i in matched or
                   (i in measured and levels[i] and strengths[i] >= .95)]
        if len(support) < max(2, len(content)/2):
            return False
        if not any(not levels[i] for i in support):
            return False
        return all(i in matched or strengths[i] >= .87 for i in content)

    def recognize(self, image):
        """Return (LaTeX, similarity) only for spans supported by this book."""
        answer = self.reader.read(image, book=self)
        if answer and image.width >= 3*image.height and image.height >= 15:
            # Roman functions can be split into several familiar book
            # glyphs, e.g. touching c and o into infinity. Defer to the
            # shared reader if two scan sizes confirm the same function.
            native = self.reader._vote(image, None)
            if native and native[1] >= .90 and _lost_function(answer[0], native[0]):
                h = 24 if image.height >= 30 else 36
                size = round(image.width*h/image.height), h
                other = self.reader._vote(image.resize(size, Image.Resampling.LANCZOS), None)
                if other and other[0] == native[0] and other[1] >= .95:
                    return None
        return answer
