"""Two small per-book residual layers around the frozen print classifier."""

import numpy as np

from . import _engine, _notation, _print


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _ridge(x, target, penalty):
    """Regularize toward zero change. Solve in the smaller dimension."""
    dual = len(x) < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.flat[::len(gram)+1] += penalty
    if dual:
        return x.T @ np.linalg.solve(gram, target)
    return np.linalg.solve(gram, x.T @ target)


def _input(x, y, p, original):
    # Restore weak glyphs toward similar clear originals of the same
    # letter. Resized copies can be inputs, never restoration targets.
    confidence = p[np.arange(len(y)), y]
    pixels = x.reshape(len(x), -1)
    unit = _unit(pixels)
    similarity = unit @ unit[original].T
    similarity[(similarity < .60) | (y[:, None] != y[original])] = 0
    weights = similarity**6 * confidence[original]**3
    mass = weights.sum(axis=1)
    weak = (mass > .32) & (confidence < .98)
    if not weak.any():
        return None
    delta = np.zeros_like(pixels)
    delta[weak] = (weights[weak] / mass[weak, None]) @ pixels[original] - pixels[weak]
    return _ridge(pixels, delta, 128.)


def _output(features, y, p):
    # Fit the missing probability mass, keeping plausible alternatives
    # visible by using a temperature of two on the frozen probabilities.
    soft = np.sqrt(p)
    error = -soft / soft.sum(axis=1, keepdims=True)
    error[np.arange(len(y)), y] += 1
    return 12 * _ridge(_unit(features), error, 1.)


def _distinct(pixels, y):
    """Do not train twice on repeated ink or on contradictory labels."""
    seen = {}
    for i, crop in enumerate(pixels):
        key = crop.tobytes()
        previous = seen.setdefault(key, i)
        if previous >= 0 and y[previous] != y[i]:
            seen[key] = -1
    return np.array([i for i in seen.values() if i >= 0], dtype=int)


def _symbol(label):
    return label.isdigit() or _notation._letter(label)


def _touching(ink, box):
    """Propose cuts through a thick join at the centre of a rejected glyph."""
    x, y, r, b = box
    h, w = b-y, r-x
    if h < 12 or not .9*h <= w <= 1.94*h:
        return
    mask = ink[y:b, x:r] > 85
    counts = mask.sum(axis=0)
    # The serif of a bold italic d may touch the next letter over
    # several columns. Test either side of the narrowest part and
    # allow a one-column overlap at the join.
    start = int(.34*w)
    cut = start + int(counts[start:int(.67*w)].argmin())
    if counts[cut] > .36*h:
        return
    for j in range(cut-1, cut+2):
        if counts[j] > .43*h:
            continue
        right = np.flatnonzero(mask[:, j:].any(axis=1))
        if len(right) < .45*h or w-j < .27*h:
            continue
        second = x+j, y+int(right[0]), r, y+int(right[-1])+1
        for i in (j, j+1):
            left = np.flatnonzero(mask[:, :i].any(axis=1))
            if len(left) >= .45*h and i >= .27*h:
                yield (x, y+int(left[0]), x+i, y+int(left[-1])+1), second


def _pair(left, right, a, b):
    """A differential, a numeric coefficient or a physically offset index."""
    h = max(a[3], b[3])-min(a[1], b[1])
    if abs(a[3]-b[3]) <= .16*h:
        return left == "d" and right in _notation._DIFFERENTIALS or left.isdigit() and _notation._letter(right)
    return _notation._letter(left) and bool(_notation._script(a, b, h, left in _notation._DESCENDERS))


class BookLayers:
    """Fit once per set of eligible reviews. No changes to the ONNX session."""

    def __init__(self, mode, pixels, labels, originals, probabilities, features):
        if mode not in ("off", "input", "output", "both"):
            raise ValueError("layers must be off, input, output or both")
        self.input = self.output = None
        y = np.array([_print.LABELS.index(label) for label in labels])
        keep = _distinct(pixels, y)
        original = keep < originals
        y = y[keep]
        self.counts = np.bincount(y[original], minlength=len(_print.LABELS))
        # A few letters can be useful visual matches without providing
        # enough independent evidence for a new set of weights.
        if original.sum() < 24 or (self.counts >= 2).sum() < 2:
            return
        if mode in ("input", "both"):
            self.input = _input(pixels[keep], y, probabilities[keep], original)
        if mode in ("output", "both"):
            self.output = _output(features[keep], y, probabilities[keep])

    @property
    def summary(self):
        return dict(input=self.input is not None, output=self.output is not None,
                    glyph_count=int(self.counts.sum()), class_count=int(np.count_nonzero(self.counts)))

    def _predict(self, model, ink, boxes, data):
        if self.input is not None:
            x = np.stack([_engine.fit_glyph(ink[y:b, x:r]) for x, y, r, b in boxes])
            flat = x.reshape(len(x), -1)
            restored = np.clip(flat + flat @ self.input, 0, 1).reshape(x.shape)
            p, features = model.predict_pixels(restored)
        else:
            p, features = (np.stack(t) for t in zip(*(data[b] for b in boxes), strict=True))
        if self.output is None:
            return p, p
        # Limit the change to each logit, including classes that do not
        # occur in this book. Do not mask the shared vocabulary.
        result = p * np.exp(np.clip(_unit(features) @ self.output, -3, 3))
        return p, result / result.sum(axis=1, keepdims=True)

    def recover_pairs(self, book, ink, views, data):
        """Retry a rejected pair of touching symbols in a short expression.

        Keep the original views. A split needs both learned predictions
        and visual support from the book on each side of the bridge.
        """
        if self.input is None and self.output is None:
            return
        reject = _print.LABELS.index(_notation.OTHER)
        rejected = dict.fromkeys(b for boxes in views if len(boxes) <= 16 for b in boxes if data[b][0].argmax() == reject)
        proposals = {b: list(_touching(ink, b)) for b in rejected}
        boxes = list(dict.fromkeys(b for cuts in proposals.values() for pair in cuts for b in pair))
        if not boxes or len(boxes) > 128:
            return
        model = book.reader.model
        data.update(_print._classify(model, ink, [[b for b in boxes if b not in data]]))
        restored, final = self._predict(model, ink, boxes, data)
        predictions = {}
        for box, a, z in zip(boxes, restored, final, strict=True):
            j = z.argmax()
            label = _print.LABELS[j]
            if (_symbol(label) and self.counts[j] and z[j] >= .88 and a[j] >= .28
                    and data[box][0][j] >= .20):
                predictions[box] = label, float(z[j])
        possible = {b: data[b] for cuts in proposals.values() for u, v in cuts
                    if u in predictions and v in predictions and _pair(predictions[u][0], predictions[v][0], u, v)
                    for b in (u, v)}
        if not possible:
            return
        matched = book._adapt(ink, possible)
        confirmed = {b: label for b, (label, _) in predictions.items() if b in matched and matched[b][0] == label}
        splits = {}
        for box, cuts in proposals.items():
            best = 0.
            for u, v in cuts:
                if u not in confirmed or v not in confirmed or not _pair(confirmed[u], confirmed[v], u, v):
                    continue
                score = min(matched[u][1], matched[v][1]) + .35*min(predictions[u][1], predictions[v][1])
                if score > best:
                    best, splits[box] = score, (u, v)
        for row, votes in list(views.items()):
            # One plausible pair can't verify a long, broken expression.
            # Allow the adjacent coefficient and power of a differential
            # when the d itself has also been recovered in this view.
            if not any(b in splits and (len(row) <= 4 or confirmed[splits[b][0]] == "d") for b in row):
                continue
            alternative = tuple(part for b in row for part in splits.get(b, (b,)))
            if len(alternative) <= 40:
                views.setdefault(alternative, set()).update(votes)

    def refine(self, model, ink, data, matches, evidence, *, digits=None):
        """Check ambiguous glyphs after the shared reader has made its cuts."""
        if self.input is None and self.output is None:
            return
        boxes = []
        for box, (p, _) in data.items():
            label = _print.LABELS[p.argmax()]
            if p.max() >= .99 and (box not in matches or matches[box][0] == label):
                continue
            x, y, r, b = box
            if max(b-y, r-x) >= 6 and _symbol(label):
                boxes.append(box)
        if not boxes:
            return
        restored, final = self._predict(model, ink, boxes, data)
        one = _print.LABELS.index("1")
        stem = _print.LABELS.index("l")
        for box, a, z in zip(boxes, restored, final, strict=True):
            p = data[box][0]
            i, n = p.argmax(), z.argmax()
            current, new = _print.LABELS[i], _print.LABELS[n]
            trained = self.counts[n] >= 2
            guess, strength, margin, vote, gap = evidence[box]
            # Some typefaces use nearly identical upright strokes for
            # l and 1. Defer these votes to the arithmetic context. An
            # isolated stroke cannot distinguish 1 from the l of lim.
            if (digits is not None and n == one and trained and i in (one, stem)
                    and guess in ("1", "l") and strength >= .86 and p[one] >= .04
                    and p[one]+p[stem] >= .93 and vote >= .25):
                digits[box] = float(z[one]), strength
                if i == stem and box not in matches:
                    continue
            if box in matches:
                # Veto a weak visual override only when the independent
                # predictions favour the original with a clear margin.
                other = matches[box][0]
                # Normalizing the height can erase the sole difference
                # between an uppercase and a lowercase reference.
                case = (current in "CcSsVvWwXxZz" and current.lower() == other.lower()
                        and self.counts[i] > 0 and strength < .96)
                if (other != current and i == n and _symbol(other) and strength < .97
                        and p[i] >= .92 and a[i] >= .87 and z[n] >= .90
                        and z[_print.LABELS.index(other)] < .07 and (trained or p[i] >= .98 or case)
                        and (margin < .052 or vote < .55 or case)):
                    del matches[box]
                continue
            # A learned correction also requires an independent match
            # to the book's print and support from the original reader.
            if not trained or guess != new or not _symbol(new):
                continue
            confirm = (z[n] >= .92 and strength >= .80 and margin > .055 and gap >= .25
                       and vote >= .31 and p[n] >= .04 and (i == n or p[i] < .85))
            change = (i != n and z[n] >= .87 and p[n] >= .025 and p[i] <= .96
                      and (a.argmax() == n or a[i] <= .70)
                      and strength > .75 and margin > .04 and gap > .15)
            if confirm or change:
                matches[box] = new, strength
