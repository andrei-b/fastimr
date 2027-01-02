"""Read short, separated runs of printed math using glyphs and their positions."""
from pathlib import Path
import re

import numpy as np
from PIL import Image

from . import _alphabet, _engine, _notation, _proportions, _special, _spatial, _variants
from ._print_segments import (_bands, _bracket_cuts, _cuts, _interline, _low_minus, _normalize, _overline, _primes,
                              _quoted_span, _runs, _slashed_pair, _three_bars, _underlined, _views)


# Keep the visual variants of Greek letters separate. In particular the
# printed forms of phi and epsilon depend on the command used to set them.
_PLAIN = _special.LABELS[:-1] + "'.,;:!?"
_EXTRA = dict(zip("∘←↪↩⇐⇔≪≫≃", (r"\circ", r"\leftarrow", r"\hookrightarrow",
                                  r"\hookleftarrow", r"\Leftarrow", r"\Leftrightarrow",
                                  r"\ll", r"\gg", r"\simeq"), strict=True))
_STYLED = tuple("\\" + style + "{" + c + "}" for style, chars in _alphabet.STYLES.items()
                for c in chars)
LABELS = tuple(dict.fromkeys([_special.tex(c) for c in _PLAIN]
                             + list(_STYLED) + list(_EXTRA.values()) + [_notation.OTHER]))


class GlyphModel:
    """Shared print classifier. Its last convolution also supplies book features."""

    def __init__(self):
        self.model = _spatial.session(Path(__file__).with_name("models") / "print.onnx")
        if self.model.get_modelmeta().custom_metadata_map.get("labels") != " ".join(LABELS):
            raise ValueError("Incompatible FastIMR print vocabulary")

    def predict(self, images):
        return self.predict_pixels(np.stack([_engine.fit_glyph(ink) for ink in images]))

    def predict_pixels(self, pixels):
        """Classify a batch of normalized 24 by 24 glyphs."""
        pixels = pixels[:, None]
        # Bound convolution workspace when a large book profile is fitted.
        if len(pixels) <= 128:
            return tuple(self.model.run(None, {"ink": pixels}))
        batches = [self.model.run(None, {"ink": pixels[i:i+128]})
                   for i in range(0, len(pixels), 128)]
        return tuple(np.concatenate(parts) for parts in zip(*batches, strict=True))


def _classify(model, ink, views):
    boxes = dict.fromkeys(box for view in views for box in view)
    if not boxes:
        return {}
    samples = [ink[y:b, x:r] for x, y, r, b in boxes]
    scores, features = model.predict(samples)
    return dict(zip(boxes, zip(scores, features), strict=True))


def _broken_cross(a, b):
    # A crack in a crossbar can detach a short dash from a plus.
    # Its centre has to sit on the midline of the taller piece.
    x, y, r, d = a
    u, v, end, stop = b
    h = max(d-y, stop-v)
    return (h >= 12 and 0 <= u-r <= .13*h and min(d-y, stop-v) <= .17*h
            and abs(y+d-v-stop) <= .16*h and .85*h <= end-x <= 1.32*h
            and .12*h <= min(r-x, end-u) <= .42*h)


def _joins(boxes, height, *, fragment=False):
    for a, b in zip(boxes, boxes[1:]):
        x, y, r, d = a
        u, v, end, stop = b
        if _broken_cross(a, b):
            yield a, (x, min(y, v), end, max(d, stop))
            continue
        narrow = (fragment and abs(y-v) <= .08*height and abs(d-stop) <= .08*height
                  and (min(r-x, end-u) < .20*height or
                       max(r-x, end-u) <= .31*height and min(d-y, stop-v) >= .78*height))
        if (u-r <= max(1, (.13 if narrow else .075)*height)
                and min(d, stop)-max(y, v) >= .63*min(d-y, stop-v)
                and (u < r or min(r-x, end-u) <= .42*height)
                and max(d-y, stop-v) >= .25*height
                and (end-x <= 1.86*max(d-y, stop-v)
                     or (abs(y-v) <= 1 and abs(d-stop) <= 1 and r-x < .4*(end-u)
                         and end-x <= 3.2*max(d-y, stop-v)))):
            # A prime sits entirely above the midline of the main letter.
            if (min(d-y, stop-v) < .6*max(d-y, stop-v)
                    and max(d, stop)-min(d, stop) > .33*height):
                continue
            yield a, (x, min(y, v), end, max(d, stop))


def _broken_type(boxes):
    """Propose whole glyphs when thin strokes are missing between pieces."""
    for i, (x, y, r, b) in enumerate(boxes[:-1]):
        # A fine diagonal can fade in the middle. Require the two
        # narrow parts to rise from left to right between other glyphs.
        u, t, end, stop = boxes[i+1]
        rise = b-t
        if (i and i+2 < len(boxes) and rise >= 11 and .18*rise <= end-x <= .55*rise
                and 0 <= u-r <= .17*rise and -.06*rise <= y-stop <= .35*rise
                and min(b-y, stop-t) >= .20*rise):
            # The low tip fades along with the middle of the stroke.
            left, right = boxes[i-1][3], boxes[i+2][3]
            floor = max(b, left, right) if max(abs(b-left), abs(b-right)) <= .12*rise else b
            yield i, 2, (x, t, end, floor), "/"
        h = b-y
        if h < 10 or not .16*h <= r-x <= .55*h:
            continue
        for count in range(2, min(len(boxes)-i, 4)+1):
            parts = boxes[i:i+count]
            u, t, end, stop = parts[-1]
            width = end-x
            if width > 1.60*h or not 0 <= u-parts[-2][2] <= .28*h:
                break
            # A detached upper serif on capital gamma sits exactly at
            # the top of the stem. A raised index normally extends higher.
            if (.58*h <= width <= .88*h and r-x <= .40*h and abs(t-y) <= .055*h
                    and .18*h <= end-u <= .46*h and .17*h <= stop-t <= .45*h
                    and all(max(s-a, d-v) <= .14*h for a, v, s, d in parts[1:-1])):
                yield i, count, (x, min(t, y), end, b), r"\Gamma"
            # An italic w can lose both hairlines. Two stems must share
            # the baseline, with the short final hook at their x-height.
            if (count < 3 or width < 1.02*h or abs(t-y) > .14*h
                    or not .23*h <= stop-t <= .76*h or end-u > .40*h):
                continue
            if (all(a >= r and y-.15*h <= v and d <= b+.15*h and s-a <= .65*h
                    for a, v, s, d in parts[1:-1])
                    and sum(max(abs(v-y), abs(d-b)) <= .15*h for _, v, _, d in parts[1:-1]) == 1):
                yield i, count, (x, min(v for _, v, _, _ in parts), end, max(d for _, _, _, d in parts)), "w"


def _division_strokes(model, ink, data):
    """Recheck a narrow, faint slash before joining adjacent glyphs."""
    slash = LABELS.index("/")
    weak = [b for b, (scores, _) in data.items()
            if .4 <= scores[slash] < .92 and scores.argmax() == slash
            and .18*(b[3]-b[1]) <= b[2]-b[0] <= .55*(b[3]-b[1])]
    if not weak:
        return
    alternatives = [np.where(ink[y:b, x:r] > cutoff, 255, 0).astype(np.uint8)
                    for x, y, r, b in weak for cutoff in (100, 125)]
    scores, _ = model.predict(alternatives)
    for box, a, b in zip(weak, scores[::2], scores[1::2], strict=True):
        if min(a[slash], b[slash]) >= .90:
            data[box] = (a if a[slash] < b[slash] else b), data[box][1]


def _repair(model, ink, views, data, *, fragment=False):
    """Reunite broken type only with evidence from the whole glyph."""
    possible = {boxes: dict(_joins(boxes, len(ink), fragment=fragment)) for boxes in views}
    missing = {box for choices in possible.values() for box in choices.values() if box not in data}
    broken = {boxes: list(_broken_type(boxes)) for boxes in views}
    missing.update(whole for options in broken.values() for _, _, whole, _ in options if whole not in data)
    # Three disconnected stems of a small italic m can look like ni.
    # Both neighbouring joins must be possible and none of the stems
    # may rise above the others as a dotted i normally would.
    triples = {}
    for boxes, options in possible.items():
        for i in range(len(boxes)-2):
            first, mid, last = boxes[i:i+3]
            if first not in options or mid not in options:
                continue
            left, right = options[first], options[mid]
            top, bottom = min(left[1], right[1]), max(left[3], right[3])
            h = bottom-top
            if (8 <= h <= .60*len(ink) and 1.12*h <= last[2]-first[0] <= 1.95*h
                    and all(y-top <= .13*h and bottom-b <= .13*h and r-x <= .72*h
                            for x, y, r, b in (first, mid, last))):
                whole = first[0], top, last[2], bottom
                triples[boxes, i] = whole
                if whole not in data:
                    missing.add(whole)
    data.update(_classify(model, ink, [missing]))
    for boxes, options in possible.items():
        restored = {}
        for start, count, whole, glyph in broken[boxes]:
            row = data[whole][0]
            if glyph == "w":
                accept = row[LABELS.index("w")] + row[LABELS.index("W")] >= .95
            else:
                accept = row[LABELS.index(glyph)] >= (.95 if glyph == "/" else .985)
            if accept:
                restored[start] = count, whole
        fixed = []
        skip = 0
        for j, box in enumerate(boxes):
            if skip:
                skip -= 1
                continue
            if j in restored:
                count, whole = restored[j]
                fixed.append(whole)
                skip = count-1
                continue
            triple = triples.get((boxes, j))
            if triple:
                whole = data[triple][0][LABELS.index("m")]
                pieces = [data[part][0].max() for part in boxes[j:j+3]]
                order = (j and data[boxes[j-1]][0][LABELS.index("(")] >= .96
                         and triple[3] <= .60*len(ink) and pieces[1] < .65)
                if (whole >= .97 and max(pieces) < .95
                        or whole >= .995 and (order or fragment and pieces[1] < .55)):
                    fixed.append(triple)
                    skip = 2
                    continue
            union = options.get(box)
            if union:
                row = data[union][0]
                i = row.argmax()
                right = data[boxes[j+1]][0]
                _, top, _, bottom = box
                _, y, _, end = boxes[j+1]
                # A smaller, offset neighbour is much more likely to be
                # a separate index than the end of a broken stroke.
                index = y-top >= .25*(bottom-top) and end-y < .72*(bottom-top)
                # Likewise a lowered index *before* a full-height letter.
                # The upper mark over the same columns is independent
                # evidence for a stacked script next to this letter.
                if (j and top-y >= .3*(end-y) and bottom-top <= .72*(end-y)
                        and boxes[j-1][3] < top-.12*(end-y)
                        and boxes[j-1][2] > box[0] and right.max() >= .94):
                    index = True
                # A crack down the middle of a small zero can turn its
                # halves into parentheses or commas.
                zero = (LABELS[i] == "0" and row[i] > .97
                        and min(bottom, end)-max(top, y) >= .82*max(bottom-top, end-y))
                # A vertical crack across both bars of an equals sign
                # can leave two small specks that look like a colon.
                equals = (LABELS[i] == "=" and row[i] > .97 and abs(top-y) <= 1
                          and abs(bottom-end) <= 1 and LABELS[right.argmax()] == "=")
                cross = _broken_cross(box, boxes[j+1])
                # Greek type can break along a thin stroke, leaving
                # two nearly full-height parts of the same symbol.
                greek = (LABELS[i] in _notation.GREEK and row[i] > .985 and not index
                         and max(abs(top-y), abs(bottom-end)) <= .12*(bottom-top)
                         and 8 <= min(bottom-top, end-y) and union[3]-union[1] <= .74*len(ink)
                         and union[2]-union[0] <= 1.4*(bottom-top)
                         and LABELS[right.argmax()] in _notation.CLOSE)
                # A slash may join its numerator into M or its denominator
                # into A. Keep the stroke between two distinct operands.
                ratio = False
                for slash in (j, j+1):
                    if not 0 < slash < len(boxes)-1:
                        continue
                    stroke = data[boxes[slash]][0]
                    if stroke[LABELS.index("/")] < .85:
                        continue
                    pair = [data[boxes[k]][0] for k in (slash-1, slash+1)]
                    if all(p.max() >= .90 and (LABELS[p.argmax()].isdigit() or
                                               _notation._letter(LABELS[p.argmax()])) for p in pair):
                        ratio = True
                        break
                letter = (not index and not ratio and not cross and row[i] > .92
                          and LABELS[i].isalpha() and LABELS[right.argmax()] not in ("'", ",")
                          and not (data[box][0][LABELS.index("j")] >= .95 and right.max() >= .95
                                   and bottom >= end+.15*(bottom-top)))
                if zero or equals or greek or letter or (cross and LABELS[i] == "+" and row[i] > .97):
                    box = union
                    skip = 1
            fixed.append(box)
        if 2 <= len(fixed) < len(boxes):
            views.setdefault(tuple(fixed), set()).update(views[boxes])


def _faint_power(model, ink, views, data):
    """Recheck empty space above a subscript on high-contrast cuts.

    The threshold that separates the two lower letters can erase the
    entire superscript. Require a clear, independent glyph in the gap.
    """
    proposals = {}
    for boxes, votes in views.items():
        if not votes or min(votes) < 120 or len(boxes) >= 40:
            continue
        for i in range(1, len(boxes)):
            _, y, end, stop = boxes[i-1]
            x, t, right, bottom = boxes[i]
            h = stop-y
            if (h < 14 or not -.10*h <= x-end <= .34*h or bottom < stop+.12*h
                    or not .42*h <= t-y <= 1.12*h or not .3*h <= bottom-t <= .92*h
                    or not _notation._letter(LABELS[data[boxes[i-1]][0].argmax()])):
                continue
            left = max(x, end)
            outer = min(right+round(.45*h), boxes[i+1][0] if i+1 < len(boxes) else ink.shape[1])
            edge = y+round(.28*h)
            if outer <= left or edge < 6:
                continue
            rows, cols = np.nonzero(ink[:edge, left:outer] > 80)
            if not len(rows):
                continue
            a, b = left+int(cols.min()), int(rows.min())
            r, d = left+int(cols.max())+1, int(rows.max())+1
            if (.25*h <= d-b <= .78*h and .13*h <= r-a <= .90*h
                    and b < y-.10*h and d < edge and a < right and t-d >= .27*h):
                proposals[boxes, i] = a, b, r, d
    if not proposals:
        return
    data.update(_classify(model, ink, [set(proposals.values()).difference(data)]))
    recovered = {}
    for (boxes, i), box in proposals.items():
        row = data[box][0]
        c = LABELS[row.argmax()]
        if row.max() >= .95 and (c in (r"\ast", "'") or c.isdigit()):
            recovered.setdefault(boxes, []).append((i, box))
    for boxes, extra in recovered.items():
        if len(boxes)+len(extra) <= 40:
            full = boxes
            for i, box in reversed(extra):
                full = full[:i+1]+(box,)+full[i+1:]
            views.setdefault(full, set()).update(views.pop(boxes))


def _unjoin(model, ink, views, data, *, fragment=False):
    """Require a matching delimiter or a visible shift to an index."""
    # A trailing comma can touch the top of a subscript, producing
    # a convincing single glyph. Only try this below the baseline.
    tails = {boxes[-1] for boxes in views if len(boxes) > 1
             and boxes[-1][1] > .43*len(ink) and boxes[-1][3] > .84*len(ink)}
    # A dotted exponent touching an upright figure can resemble a
    # single ornate letter. Inspect only isolated, nearly square fields.
    ornate = {boxes[0] for boxes in views if fragment and len(boxes) == 1
              and .85*len(ink) <= ink.shape[1] <= 1.46*len(ink)
              and LABELS[data[boxes[0]][0].argmax()].startswith(r"\math")}
    # A parenthesis joined to the stem of its argument can resemble
    # a Greek letter. A lone matching delimiter gives a reason to test
    # that cut even on otherwise confident predictions.
    unpaired = set()
    functions = set()
    brackets = {}
    for boxes in views:
        labels = [LABELS[data[b][0].argmax()] for b in boxes]
        for i, label in enumerate(labels):
            if label in _notation.OPEN and i+1 < len(boxes) and _notation.OPEN[label] not in labels:
                unpaired.add(boxes[i+1])
            if label in _notation.CLOSE and i and not any(_notation.OPEN.get(c) == label for c in labels):
                unpaired.add(boxes[i-1])
                if data[boxes[i]][0].max() >= .97:
                    brackets[boxes[i-1]] = boxes[i]
            # Thin upright letters in a two-letter operator can touch.
            # Require a separate argument in a mathematical expression.
            if (i+1 < len(labels) and "=" in labels and _notation._letter(label)
                    and (labels[i+1] in _notation.OPEN or labels[i+1].isupper())
                    and data[boxes[i]][0].max() < .98):
                x, y, end, stop = boxes[i]
                if .78*(stop-y) <= end-x <= 1.45*(stop-y) and boxes[i+1][0]-end >= .24*(stop-y):
                    functions.add(boxes[i])
    options = {box: list(_cuts(ink, box)) for box in dict.fromkeys(b for v in views for b in v)
               if (box in tails or box in ornate or box in unpaired or box in functions or data[box][0].max() < .90
                   or LABELS[data[box][0].argmax()] == _notation.OTHER)}
    for box, closing in brackets.items():
        options[box].extend(_bracket_cuts(ink, box, closing))
    # One threshold may isolate an overlapping index while breaking
    # another on the same line. Reuse an independently measured split
    # only when it accounts for exactly the rejected glyph's footprint.
    observed = set()
    if fragment and options:
        for boxes in views:
            for a, b in zip(boxes, boxes[1:]):
                if b[0] > a[2] or b[2] <= a[2] or (b[3]-a[3])*(b[1]-a[1]) <= 0:
                    continue
                joined = a[0], min(a[1], b[1]), b[2], max(a[3], b[3])
                if joined in options and LABELS[data[joined][0].argmax()] == _notation.OTHER:
                    options[joined].append((a, b))
                    observed.add((a, b))
    # In a heavy, touching differential the left letter's serif can
    # continue through the bridge. Try the dense core of that letter
    # inside matching parentheses. Keep the two original cuts as well.
    enclosed = {boxes[i] for boxes in views for i in range(1, len(boxes)-1)
                if options.get(boxes[i]) and LABELS[data[boxes[i]][0].argmax()] == _notation.OTHER
                and LABELS[data[boxes[i-1]][0].argmax()] == "("
                and LABELS[data[boxes[i+1]][0].argmax()] == ")"}
    for box in enclosed:
        for (x, y, r, b), (a, t, u, v) in list(options[box]):
            h = b-y
            if (h < 18 or not .53*h <= r-x <= .85*h or abs(b-v) > .12*h or a != r
                    or (ink[[y, b-1], x:r] > 80).sum(1).max() > .18*h):
                continue
            # The neighbouring parenthesis can reach one column
            # inside the second letter at its upper right.
            rows = np.flatnonzero((ink[t:v, a:u-1] > 80).any(axis=1))
            if (len(rows) and y+.21*h <= t+rows[0] <= y+.44*h
                    and np.count_nonzero(ink[t:t+rows[0], u-1] > 80) <= .15*h):
                options[box].append(((x, y+1, r-1, b-1), (a, int(t+rows[0]), u, v)))
    # The first prime of a double derivative can touch a letter. Where
    # one view sees a second prime and another joins all three glyphs,
    # test the bridge and require two separate tapered strokes.
    primes = set()
    for boxes in views:
        for box, next_box in zip(boxes, boxes[1:]):
            if not options.get(box) or data[next_box][0][LABELS.index("'")] < .96:
                continue
            x, y, _, b = box
            _, t, r, d = next_box
            whole = x, min(y, t), r, max(b, d)
            if whole not in data or r <= box[2] or b-d < .40*(b-y):
                continue
            for base, mark in options[box]:
                tail = mark[0], min(t, mark[1]), r, max(d, mark[3])
                if (base, tail) not in primes and _primes(ink, tail, False) == "''":
                    primes.add((base, tail))
                    options.setdefault(whole, []).append((base, tail))
    missing = {part for cuts in options.values() for pair in cuts for part in pair if part not in data}
    if not any(options.values()):
        return
    data.update(_classify(model, ink, [missing]))
    for boxes, votes in list(views.items()):
        labels = [LABELS[data[b][0].argmax()] for b in boxes]
        fixed = []
        for position, box in enumerate(boxes):
            best, chosen = .87, [box]
            for a, b in options.get(box, ()):
                u, v = data[a][0], data[b][0]
                score = u.max() if (a, b) in primes else min(u.max(), v.max())
                if score <= best:
                    continue
                left, right = LABELS[u.argmax()], LABELS[v.argmax()]
                h = box[3]-box[1]
                if (a, b) in primes:
                    valid = score >= .98 and _notation._letter(left) and v.max() < .80
                elif box in ornate:
                    valid = (left.isdigit() and right == "i" and score >= .975
                             and a[3]-b[3] >= .25*h and .45*h <= b[3]-b[1] <= .75*h
                             and a[1] >= b[1] and b[2]-b[0] <= .7*(a[2]-a[0]))
                elif box in tails and box == boxes[-1] and right == "," and _notation._letter(left):
                    valid = (score >= .96 and a[1]-b[1] >= .26*h and a[3]-b[3] >= .32*h
                             and b[3]-a[1] <= .26*h and b[2]-b[0] <= .65*(a[2]-a[0]))
                elif box in functions and left+right in _notation._SHORT_NAMES:
                    valid = (score >= .99 and abs(a[3]-b[3]) <= .10*h and b[1]-a[1] >= .10*h
                             and min(a[3]-a[1], b[3]-b[1]) >= .6*h)
                elif (left == "i" and right == "n" and position and labels[position-1] in ("s", "S")
                      and labels[position] == _notation.OTHER and (fragment or "=" in labels)):
                    # A touching i and n can look like a dotted m. The
                    # two short letters of sin must share the x-height.
                    s = boxes[position-1]
                    valid = (score >= .98 and b[1]-a[1] >= .18*h and abs(s[1]-b[1]) <= .13*h
                             and abs(s[3]-b[3]) <= .1*h and a[0]-s[2] <= .20*h)
                elif (left.isdigit() and right.isdigit() and score >= .985
                      and 0 < position < len(boxes)-1 and not labels[position].isdigit()
                      and labels[position-1].isdigit() and labels[position+1].isdigit()):
                    # Two touching figures in a long number can resemble
                    # a single letter. Check width, baseline and the two
                    # neighbours before accepting a cut at a narrow bridge.
                    digits = (boxes[position-1], a, b, boxes[position+1])
                    valid = (1.02*h <= box[2]-box[0] <= 1.65*h
                             and all(.40*h <= r-x <= .85*h and abs(y-box[1]) <= .12*h
                                     and abs(d-box[3]) <= .12*h for x, y, r, d in digits)
                             and all(-.08*h <= q[0]-p[2] <= .22*h for p, q in zip(digits, digits[1:])))
                elif data[box][0].max() >= .90 and LABELS[data[box][0].argmax()] != _notation.OTHER:
                    if box not in unpaired or score < .985:
                        continue
                    valid = ((position+1 < len(boxes) and _notation.OPEN.get(left) == labels[position+1]
                              and left not in labels and (_notation._letter(right) or right.isdigit()))
                             or (position > 0 and _notation.OPEN.get(labels[position-1]) == right
                                 and right not in labels and _notation._letter(left)))
                elif right == r"\ast" and (_notation._letter(left) or left in _notation.CLOSE):
                    # The rays can touch an italic capital at its upper
                    # right corner. A centred asterisk is a binary sign.
                    size = b[3]-b[1]
                    valid = (score >= .98 and .22*h <= size <= .52*h and size >= 6
                             and .72*size <= b[2]-b[0] <= 1.28*size
                             and b[3] <= box[1]+.55*h and a[3]-a[1] >= .82*h)
                elif left in _notation.OPEN and (_notation._letter(right) or right.isdigit() and score >= .98):
                    valid = labels.count(_notation.OPEN[left]) > labels.count(left)
                elif _notation._letter(left) and right == ",":
                    valid = ("," in labels and b[1] > a[1]+.45*h and b[3] > a[3] and score >= .95)
                elif _notation._letter(left) and right in _notation.CLOSE:
                    valid = any(label in _notation.OPEN and _notation.OPEN[label] == right for label in labels)
                elif (labels[position] == _notation.OTHER and score >= .985
                      and (left in _notation._LETTERS or left in _notation.GREEK or left.isdigit())
                      and (right in _notation._LETTERS or right in _notation.GREEK)
                      and a[1]-b[1] >= .15*h and a[3]-b[3] >= .24*h):
                    # The head of an italic base can touch a letter
                    # exponent. Keep the entire descending stroke of
                    # q or p on its side of the narrow bridge.
                    valid = (.35*h <= b[3]-b[1] <= .76*h and a[3]-a[1] >= .59*h
                             and .16*h <= b[2]-b[0] <= .78*h
                             and .30*h <= a[2]-a[0] <= 1.28*h
                             and b[2]-b[0] <= .95*(a[2]-a[0]))
                elif left.isalpha() and right.isalpha() and score >= .985:
                    # In bold type the differential or the two letters
                    # of an exponent may form a single connected island.
                    # In a stacked formula the rest of the equation can
                    # be outside the crop (such as the dx in a denominator).
                    in_pair = (0 < position < len(boxes)-1 and left == "d"
                               and labels[position-1] == "(" and labels[position+1] == ")")
                    differential = (left == "d" and right in _notation._DIFFERENTIALS
                                    and (fragment or (position and labels[position-1] in _notation.CLOSE
                                                      and box[0]-boxes[position-1][2] >= .14*h)
                                         or position >= 2 and labels[position-2] == right
                                         and labels[position-1].isdigit() and boxes[position-1][3] < a[1]+.7*h))
                    valid = (box[2]-box[0] >= 1.05*h and abs(b[3]-a[3]) <= .16*h
                             and min(b[3]-b[1], a[3]-a[1]) >= .55*h
                             and (in_pair or (differential or "=" in labels)
                                  and min(a[2]-a[0], b[2]-b[0]) >= .45*h))
                else:
                    shifted = (abs(a[1]-b[1]) >= .24*h and abs(a[3]-b[3]) >= .24*h
                               and min(a[3], b[3])-max(a[1], b[1]) <= .26*h)
                    low = (score >= .965 and b[3]-a[3] >= max(2, .14*h) and b[1]-a[1] >= .095*h
                           and b[2]-b[0] <= .9*(a[2]-a[0]))
                    raised = (score >= .98 and a[3]-b[3] >= .28*h and b[1] <= a[1]+.08*h
                              and .36*h <= b[3]-b[1] <= .72*h
                              and .18*h <= b[2]-b[0] <= .7*h)
                    measured = ((a, b) in observed and score >= .985 and abs(a[1]-b[1]) >= .28*h
                                and abs(a[3]-b[3]) >= .12*h and b[3]-b[1] <= .78*h
                                and b[2]-b[0] <= .95*(a[2]-a[0]))
                    valid = (right.isdigit() and (_notation._letter(left) and (shifted or low or raised or measured)
                                                   or left.isdigit() and raised))
                if valid:
                    best, chosen = score, [a, b]
            fixed.extend(chosen)
        if len(boxes) < len(fixed) <= 40:
            views.setdefault(tuple(fixed), set()).update(votes)


def _slashed(model, ink, views, data):
    """Keep slanted fractions together as a single baseline or index atom."""
    pairs = {}
    for box in dict.fromkeys(b for boxes in views for b in boxes[1:]):
        row = data[box][0]
        if LABELS[row.argmax()] == _notation.OTHER or row.max() < .70:
            if cut := _slashed_pair(ink, box):
                pairs[box] = cut
    if not pairs:
        return {}
    scores, _ = model.predict([part for cut in pairs.values() for part in cut])
    marks = {}
    for box, upper, lower in zip(pairs, scores[::2], scores[1::2], strict=True):
        a, b = LABELS[upper.argmax()], LABELS[lower.argmax()]
        strength = float(min(upper.max(), lower.max()))
        if a.isdigit() and b.isdigit() and strength >= .91:
            marks[box] = a+"/"+b, strength, box
    # A minus in a negative index can run under the foot of the base.
    # Require both its shape and the neighbouring fraction to agree.
    for boxes, votes in list(views.items()):
        for i, box in enumerate(boxes):
            if not i or box not in marks:
                continue
            split = _low_minus(ink, boxes[i-1])
            if not split:
                continue
            base, sign = split
            if abs(sign[1]+sign[3]-box[1]-box[3]) > .26*(box[3]-box[1]):
                continue
            data.update(_classify(model, ink, [split]))
            letter, minus = data[base][0], data[sign][0]
            if (letter.max() > .96 and _notation._letter(LABELS[letter.argmax()])
                    and minus[LABELS.index("-")] >= .95):
                fixed = boxes[:i-1]+split+boxes[i:]
                views.setdefault(fixed, set()).update(votes)
    return marks


def _stacked(model, ink, views, data):
    parts = {box: bands for box in dict.fromkeys(b for boxes in views for b in boxes)
             if (bands := _bands(ink, box))}
    missing = {box for _, *pair in parts.values() for box in pair if box not in data}
    data.update(_classify(model, ink, [missing]))
    marks = {}
    above_index = {upper for boxes in views for upper, lower in zip(boxes[1:], boxes[2:])
                   if upper[3] < lower[1]-.12*len(ink)
                   and min(upper[2], lower[2])-max(upper[0], lower[0]) >= .5*(lower[2]-lower[0])}
    for box in dict.fromkeys(b for boxes in views for b in boxes):
        score = data[box][0]
        label = LABELS[score.argmax()]
        if label in ("<", ">") and _underlined(ink, box):
            marks[box] = (r"\geq" if label == ">" else r"\leq"), float(score.max()), box
        elif label in ("=", r"\equiv") and _three_bars(ink, box):
            # A worn third bar can leave the network uncertain between
            # equality and an arrow. Three separate, evenly spaced bars
            # spanning the width give independent evidence of equivalence.
            marks[box] = r"\equiv", max(.90, float(score.max())), box
        elif label == "'" or score.max() < .80 or box in above_index:
            # Even a bilevel scan of an italic n or m can have fully
            # disconnected stems. Keep confident letters unless there
            # is a separate lower index in the same column.
            if primes := _primes(ink, box, label == "'" and score.max() >= .6):
                if len(primes) > 1 or label == "i" and score[LABELS.index("'")] >= .14:
                    marks[box] = primes, .985, box
    for box, (kind, upper, lower) in parts.items():
        first = data[upper][0]
        last = data[lower][0]
        if kind == "fragment":
            index = last.argmax()
            if (LABELS[index].isdigit() and last[index] > .99
                    and LABELS[data[box][0].argmax()] in ("i", "j")):
                marks[box] = LABELS[index], float(last[index]), lower
            continue
        if kind == "relation":
            tilde = first[LABELS.index(r"\sim")]
            bar = last[LABELS.index("-")]
            if min(tilde, bar) >= .9:
                marks[box] = r"\simeq", float(min(tilde, bar)), box
            continue
        i = last.argmax()
        c = LABELS[i]
        if (kind == "dot" and c.isdigit() and last[i] >= .99
                and LABELS[data[box][0].argmax()] in (r"\delta", _notation.OTHER)):
            marks[box] = c, float(last[i]), lower
            continue
        if c in ("i", "j", "I", "J", "l") or not _notation._letter(c) or last[i] < .68:
            continue
        # A small printed dot can be twice as wide as it is high in a
        # low-resolution scan. Keep a strong whole-letter reading.
        dotted = data[box][0][[LABELS.index("i"), LABELS.index("j")]].max()
        if (kind == "bar" and dotted >= .96 and upper[2]-upper[0] <= .60*(box[2]-box[0])
                or kind == "dot" and (first[LABELS.index(".")] < .9
                                      or LABELS[data[box][0].argmax()] in ("i", "j"))):
            continue
        marks[box] = "\\" + kind + "{" + c + "}", float(last[i]), lower
    # Compare an ambiguous accented letter to unaccented print at
    # the same size and baseline in this span.
    for box, (mark, strength, stem) in marks.items():
        if stem == box or strength >= .90 or not re.fullmatch(r"\\(?:bar|dot)\{[a-zA-Z]\}", mark):
            continue
        alternate = mark[-2].swapcase()
        if alternate not in LABELS or data[stem][0][LABELS.index(alternate)] < .08:
            continue
        x, y, end, stop = stem
        for other, (row, _) in data.items():
            a, b, r, d = other
            if (abs(b-y) <= 1 and abs(stop-d) <= 1 and abs(end-x-r+a) <= 1
                    and abs(a-x) > end-x and row[LABELS.index(alternate)] >= .99):
                marks[box] = mark[:-2] + alternate + "}", .94, stem
                break
    return marks


def _norm_bars(labels, strengths, boxes, data, height):
    """A thin bracket beside a bar can be the second stroke of a norm."""
    # Two right brackets cannot enclose a value. Very thin, aligned
    # strokes enclosing an operand before a relation can be absolute
    # value bars with a few extra pixels at their tips. Keep a balanced
    # pair of square brackets intact.
    if (len(labels) >= 5 and labels[0] in ("|", "]")
            and labels[2] in ("|", "]") and "]" in labels[:3:2]
            and _notation._letter(labels[1]) and labels[3] in _notation._RELATIONS
            and all(b-y >= .85*height and r-x <= .105*(b-y) for x, y, r, b in boxes[:3:2])):
        bar, bracket = LABELS.index("|"), LABELS.index("]")
        probs = [data[box][0] for box in boxes[:3:2]]
        if (min(p[bar] for p in probs) >= .01 and max(p[bar] for p in probs) >= .2
                and all(p[bar]+p[bracket] >= .92 for p in probs)):
            for j, p in zip((0, 2), probs, strict=True):
                labels[j], strengths[j] = "|", min(.97, float(p[bar]+p[bracket]))
    if labels.count("|") < 3:
        return
    indices = []
    certain = 0
    i = 0
    while i+1 < len(labels):
        pair = labels[i:i+2]
        if "|" not in pair or not all(c in ("|", "[", "]") for c in pair):
            i += 1
            continue
        x, y, e, b = boxes[i]
        a, t, r, d = boxes[i+1]
        if (min(b-y, d-t) < .64*height or max(e-x, r-a) > .14*min(b-y, d-t)
                or not 0 <= a-e <= .18*height or max(abs(t-y), abs(d-b)) > .10*height):
            i += 1
            continue
        if pair == ["|", "|"]:
            certain += 1
        else:
            j = i + int(pair[0] == "|")
            probs = data[boxes[j]][0]
            bar = float(probs[LABELS.index("|")])
            if bar < .02 or (bar < .12 and max(e-x, r-a) > .10*min(b-y, d-t)):
                return
        indices.extend((i, i+1))
        i += 2
    if certain and len(indices) % 4 == 0:
        thin = [LABELS.index(c) for c in "|[]"]
        for j in indices:
            labels[j] = "|"
            strengths[j] = min(1., float(data[boxes[j]][0][thin].sum()))


def _spaced_trig(plain, name, boxes, i):
    """Check compact upright type and the gap before its first argument."""
    if i+3 >= len(boxes):
        return False
    a, b, d, argument = boxes[i:i+4]
    h = d[3]-d[1]
    if argument[0]-d[2] < .34*h or max(b[0]-a[2], d[0]-b[2]) > .25*h:
        return False
    if plain == "sin":
        return name[1:] == ["i", "n"] and a[1]-b[1] >= .24*h
    return name[0] in ("c", r"\subset") and a[2]-a[0] <= .95*h


def _function_case(labels, strengths, boxes, data, height, *, fragment=False):
    """Resolve ambiguous letters in a function using adjacent x-heights."""
    if not fragment and not any(c in _notation._RELATIONS or c in _notation.OPEN for c in labels):
        return
    for i in range(len(labels)-3+int(fragment)):
        name = labels[i:i+3]
        # A square-shouldered lowercase n may look like capital pi.
        # Use the height of s and the dot of i before a numeric argument.
        if (name == ["s", "i", r"\Pi"] and i+3 < len(labels) and labels[i+3].isdigit()):
            a, dot, last, number = boxes[i:i+4]
            h = a[3]-a[1]
            if (max(abs(a[d]-last[d]) for d in (1, 3)) <= .12*h
                    and a[1]-dot[1] >= .22*h and max(dot[0]-a[2], last[0]-dot[2]) < .4*h
                    and number[0]-last[2] >= .25*h and number[3]-number[1] >= 1.18*h):
                labels[i+2] = "n"
            continue
        if not any(c in ("S", "O", "C", "0", r"\subset", r"\mathbb{S}", r"\mathfrak{i}") for c in name):
            continue
        plain = "".join(c[-2] if c in (r"\mathbb{S}", r"\mathfrak{i}") else "c" if c == r"\subset" else c
                        for c in name).lower().replace("0", "o")
        if plain not in ("sin", "cos") or (i+3 < len(labels) and not (
                _notation._letter(labels[i+3]) or labels[i+3] == "(" or labels[i+3].isdigit())):
            continue
        # A true capital is taller than the n or the other round letters.
        short = [boxes[i+j] for j, c in enumerate(plain) if c != "i"]
        if any(max(b[d] for b in short)-min(b[d] for b in short) > .10*height for d in (1, 3)):
            continue
        # A condensed c at the start of an operand can resemble the
        # subset relation. Combine only readings of those same strokes.
        if (min(strengths[i:i+3]) >= .60 and _spaced_trig(plain, name, boxes, i)
                and (not i or labels[i-1] in _notation.SIGNS or labels[i-1] in _notation.OPEN
                     or name[0] != r"\subset" and boxes[i][0]-boxes[i-1][2] >= .20*height)):
            labels[i:i+3] = list(plain)
            for j, c in enumerate(plain, i):
                if strengths[j] < .95 and c in "cos" and boxes[j] in data:
                    same = ("c", "C", r"\subset") if c == "c" else (c, c.upper())
                    row = data[boxes[j]][0]
                    strengths[j] = max(strengths[j], min(1., sum(float(row[LABELS.index(v)]) for v in same)))
            continue
        if name[0] == r"\subset":
            continue
        for j, c in enumerate(plain, i):
            if labels[j] == c:
                continue
            prob = float(data[boxes[j]][0][LABELS.index(c)])
            if (labels[j] == "0" and i and labels[i-1] in _notation._RELATIONS
                    and name[0] == "c" and name[2] == "s" and i+3 < len(labels)):
                # In a diagram the italic o may be indistinguishable
                # from 0. Check the word spacing as well as x-height.
                a, b, d = short
                h = b[3]-b[1]
                if (max(b[0]-a[2], d[0]-b[2]) <= .10*h
                        and boxes[i+3][0]-d[2] >= .22*h and a[0]-boxes[i-1][2] >= .18*h
                        and min(strengths[i], strengths[i+2]) >= .95):
                    labels[j], strengths[j] = c, min(.96, strengths[j])
                    continue
            if prob >= (.16 if labels[j] == "0" else .005):
                labels[j], strengths[j] = c, min(1., strengths[j]+prob)


def _baseline_case(labels, strengths, boxes, data):
    """Compare a possible descender with the short letters in a relation."""
    for i, label in enumerate(labels):
        if label not in ("v", "y", "X", "V", "W", "Z", "C", "S"):
            continue
        x, y, end, stop = boxes[i]
        height = stop-y
        if height < 12 or boxes[i] not in data:
            continue
        row = data[boxes[i]][0]
        if label.isupper():
            # A capital normally reaches above a lowercase descender.
            # Either side of the adjacent sign can supply that baseline.
            lower = float(row[LABELS.index(label.lower())])
            if lower < (.005 if label == "X" else .08):
                continue
            for step in (1, -1):
                j = i + 2*step
                if (0 <= j < len(labels) and labels[i+step] in _notation.SIGNS
                        and labels[j] in ("y", "p", "q", "g") and strengths[j] >= .95):
                    _, top, _, bottom = boxes[j]
                    if abs(top-y) <= .08*height and 1.24*height <= bottom-top <= 1.58*height:
                        labels[i], strengths[i] = label.lower(), min(.98, strengths[i]+lower)
                        break
        elif (i+2 < len(labels) and labels[i+1] in _notation._RELATIONS
              and min(row[LABELS.index(c)] for c in ("v", "y")) >= .1):
            others = [b for c, b in zip(labels[i+2:i+8], boxes[i+2:i+8])
                      if c in ("a", "c", "e", "n", "o", "s", "u", "v", "x")]
            if len(others) >= 2 and all(abs(b[1]-y) <= .10*height and
                                         .14*height <= stop-b[3] <= .36*height for b in others):
                labels[i] = "y"
                strengths[i] = min(.98, float(row[LABELS.index("y")]+row[LABELS.index("v")]))


def _small_arguments(labels, strengths, levels, boxes):
    """Use a comma-separated list and its parentheses to measure x-height."""
    for i in range(len(labels)-4):
        if labels[i] != "(" or labels[i+2] != ",":
            continue
        end = i+4
        while end < len(labels) and labels[end] == ",":
            end += 2
        if end >= len(labels) or labels[end] != ")" or any(levels[i:end+1]):
            continue
        h = min(boxes[j][3]-boxes[j][1] for j in (i, end))
        arguments = range(i+1, end, 2)
        if h < 20 or not all(_notation._letter(labels[j]) for j in arguments):
            continue
        peers = [boxes[j] for j in arguments if labels[j] in _notation._SHORT_LETTERS and strengths[j] >= .95]
        for j in arguments:
            if labels[j] not in {"C", "S", "V", "W", "X", "Z"}:
                continue
            _, y, _, b = boxes[j]
            if (.40*h <= b-y <= .64*h and any(.42*h <= stop-t <= .72*h
                    and max(abs(y-t), abs(b-stop)) <= .15*h and b-y <= 1.10*(stop-t)
                    for _, t, _, stop in peers)):
                yield labels[j].lower(), y, b


def _short_letter(labels, strengths, levels, boxes, data, matched, layout=None):
    """Distinguish lowercase type from a florid capital at a similar cut."""
    # A book template is normalized to the same canvas for S and s.
    # Keep the original scale in a long row with several clear letters.
    peers = []
    if len(labels) >= 6 and "=" in labels:
        peers = [(c, t, b) for c, score, level, (_, t, _, b) in zip(labels, strengths, levels, boxes, strict=True)
                 if score >= .92 and not level and len(c) == 1 and c in "acemnorsuvwxz"]
    arguments = list(_small_arguments(labels, strengths, levels, boxes))
    for i, label in enumerate(labels):
        if label in "CcSsVvWwXxZz" and len(label) == 1 and not levels[i] and boxes[i] in data:
            row = data[boxes[i]][0]
            lower = float(row[LABELS.index(label.lower())])
            total = lower+float(row[LABELS.index(label.upper())])
            if lower < .002 or total < .95 or lower > .98:
                continue
            script = (i+1 < len(labels) and levels[i+1] in ("_", "^") and strengths[i+1] >= .94
                      and _proportions.short_base(layout, levels[i+1], labels[i+1], boxes[i], boxes[i+1]))
            _, y, _, b = boxes[i]
            # Compare a single argument with both the function capital
            # and the full-height parentheses. The normalized outline of
            # a serif S alone often cannot decide the case.
            if (i not in matched and i >= 2 and i+1 < len(labels) and labels[i-1] == "("
                    and labels[i+1] == ")" and labels[i-2] in _notation._LETTERS
                    and labels[i-2].isupper() and strengths[i-2] >= .90 and total-lower >= .06
                    and b-y >= 16 and b-y >= .77*(boxes[i-1][3]-boxes[i-1][1])
                    and max(abs(y-boxes[i-2][1]), abs(b-boxes[i-2][3])) <= .10*(b-y)):
                labels[i], strengths[i] = label.upper(), min(.97, total)
                continue
            small = lower >= .01 and any(c == label.lower() and max(abs(y-t), abs(b-end)) <= .12*(b-y)
                                         for c, t, end in arguments)
            row_matches = [c for c, t, end in peers if max(abs(y-t), abs(b-end)) <= .14*(b-y)]
            same_line = len(row_matches) >= 3 and len(set(row_matches)) >= 2 and b-y >= 14
            # Overrule a matched capital only when the same lowercase
            # letter occurs at this height alongside another short letter.
            repeat = same_line and label.lower() in row_matches
            if ((i not in matched and (small or script and lower >= .01 or same_line and lower >= .10))
                    or repeat and (lower >= .02 or script)):
                if label.isupper():
                    matched.discard(i)
                labels[i], strengths[i] = label.lower(), min(.97, total)
            continue
        if (levels[i] or i in matched or strengths[i] >= .97 or not label.startswith(r"\mathcal{")
                or label[-2].lower() not in "acemnorsuvwxz"):
            continue
        x, y, r, b = boxes[i]
        h = b-y
        if h < 12:
            continue
        # Compare with both scales on the same baseline. An italic c
        # and a script C can have almost identical normalized outlines.
        sizes = [(labels[j], v-t) for j, (_, t, _, v) in enumerate(boxes)
                 if j != i and len(labels[j]) == 1 and not levels[j] and strengths[j] >= .85 and abs(v-b) <= .12*h]
        if (not any(c in "acemnorsuvwxz" and abs(size-h) <= .12*h for c, size in sizes)
                or not any(c.isupper() and 1.28*h <= size <= 1.85*h for c, size in sizes)):
            continue
        small = label[-2].lower()
        index = LABELS.index(small)
        if data[boxes[i]][0][index] < .04:
            continue
        # Also require a second, nearly identical segmentation to
        # independently classify the ink as the lowercase alternative.
        if any(row[index] >= .84 and max(abs(x-a), abs(y-t), abs(r-u), abs(b-v)) <= 1
               for (a, t, u, v), (row, _) in data.items()):
            labels[i], strengths[i] = small, .94


def _filled_equals(ink, left, box, right):
    """Two heavy strokes fused at one end on a coarse scan."""
    x, y, r, b = box
    h, w = b-y, r-x
    if not (6 <= h <= 16 and 1.25*h <= w <= 3*h):
        return False
    for near in (left, right):
        height = near[3]-near[1]
        if h > .50*height or abs(y+b-near[1]-near[3]) > .23*height:
            return False
    band = ink[y:b, x:r] > 160
    # Each bar must have a dense row on both sides of the gap.
    third = h//3
    if min(band[:third].sum(1).max(), band[-third:].sum(1).max()) < .80*w:
        return False
    edge = max(2, round(.20*w))
    return any((~band[third:-third, side]).all(axis=1).any()
               for side in (slice(edge), slice(-edge, None)))


def _dot_over_stem(ink):
    """A detached dot above the start of a small italic stroke."""
    h, w = ink.shape
    if h < 10 or not .22*h <= w <= .72*h:
        return False
    dark = ink > 100
    bands = _runs(dark.any(axis=1))
    if len(bands) != 2:
        return False
    (a, b), (c, d) = bands
    if not (.12*h <= b-a <= .32*h and c-b <= .22*h and d-c >= .52*h):
        return False
    x = np.flatnonzero(dark[a:b].any(axis=0))
    return .55*(b-a) <= x[-1]-x[0]+1 <= 1.55*(b-a) and x.mean() >= .40*(w-1)


def _read_glyphs(boxes, data, *, fragment=False, ink=None):
    top = min(box[1] for box in boxes)
    height = max(box[3] for box in boxes)-top
    if height < 9:
        return None
    labels, strengths = [], []
    for box in boxes:
        x, y, end, stop = box
        w, h = end-x, stop-y
        row, _ = data[box]
        best = row.argmax()
        c, strength = LABELS[best], float(row[best])
        # A small stop after a superscript rests on the original baseline.
        if (len(labels) >= 2 and len(labels[-2]) == 1 and labels[-2].isupper()
                and len(labels)+1 == len(boxes) and abs(stop-boxes[-3][3]) <= .05*height
                and h <= .23*height and h <= 1.65*w and w <= .23*height and row[LABELS.index(".")] >= .25
                and _notation._script(boxes[-3], boxes[-2], height, False) == "^"):
            c, strength = ".", max(.95, float(row[LABELS.index(".")]))
        # After a matched pair the closing arc often descends past
        # the baseline. Compare a weak stop with the adjoining letters.
        elif (c in (",", ".") and labels and labels[-1] in _notation.CLOSE
                and len(labels)+1 == len(boxes) and h <= .25*height and w <= .24*height
                and y >= top+.58*height and stop <= boxes[-2][3]-.10*height
                and h <= 1.65*w and row[LABELS.index(".")] >= .15
                and any(ch in _notation.OPEN and _notation.OPEN[ch] == labels[-1] for ch in labels)):
            c, strength = ".", max(.95, strength)
        elif c in (",", "'") and y >= top+.47*height and h <= .4*height and w <= .27*height:
            # A prime and a comma can use exactly the same piece of
            # type. Only pool those votes below a matched delimiter.
            if (labels and labels[-1] in _notation.CLOSE and len(labels)+1 == len(boxes)
                    and stop >= boxes[-2][3]-.08*height and h >= 1.4*w
                    and any(_notation.OPEN.get(ch) == labels[-1] for ch in labels)):
                strength = max(strength, min(.98, float(row[LABELS.index(",")]+row[LABELS.index("'")])))
            c = ","
        elif (c == "i" and strength >= .5 and ink is not None and
              (y >= top+.47*height or fragment and row[LABELS.index("4")] >= .20)
              and _dot_over_stem(ink[y:stop, x:end])):
            # A broken 4 can share the shape of the stem but cannot
            # account for both independent islands of an italic i.
            strength = max(strength, min(.94, strength+float(row[LABELS.index("4")])))
        elif (labels == [r"\int"] and strength >= .92 and h >= .12*height
              and (_notation._letter(c) or c.isdigit())):
            # A limit on a display-sized integral can be as short as
            # punctuation when measured against the operator.
            pass
        elif (y >= top+.47*height and h <= .335*height and w <= .235*height
              and not (c == "." and (strength >= .90 or strength >= .70 and h <= 1.5*w
                                      and len(labels)+1 == len(boxes) or strength >= .85 and h <= 1.8*w
                                      and len(labels)+1 == len(boxes)))
              and h >= 1.25*w and h >= .205*height and c not in "0123456789" and not (c.isalpha() and strength > .98)):
            c, strength = ",", .9
        elif y >= top+.43*height and h < .224*height and w <= .25*height and w >= .69*h:
            c, strength = ".", .99
        elif stop <= top+.48*height and h <= .44*height and w <= .27*height and c in (",", "'"):
            c = "'"
        elif c in (r"\rightarrow", r"\longrightarrow") and w <= 1.15*height:
            c = r"\to"
        elif c == r"\div" and w < .43*h and row[LABELS.index(":")] > .13:
            c, strength = ":", float(row[LABELS.index(":")]+strength)
        elif (ink is not None and strength < .70 and c != "=" and row[LABELS.index("=")] >= .25
              and 0 < len(labels) < len(boxes)-1
              and _filled_equals(ink, boxes[len(labels)-1], box, boxes[len(labels)+1])):
            c, strength = "=", min(.96, float(row[LABELS.index("=")])+strength)
        elif (c == "]" and fragment and labels and labels[-1] == ")" and strength >= .5
              and abs(y-boxes[len(labels)-1][1])+abs(stop-boxes[len(labels)-1][3]) <= .16*h
              and h >= .72*height and w <= .30*h):
            # The opening square bracket can lie on the other side
            # of a fraction or root. The full row must still balance.
            strength = max(strength, min(.94, strength + float(row[LABELS.index("l")])))
        elif (c == "]" and "[" not in labels
              and row[LABELS.index("1")] > (.035 if y > top+.34*height else .07)):
            c, strength = "1", float(row[LABELS.index("1")]+strength)
        elif (c.startswith(r"\mathbb{") and stop <= top+.51*height
              and row[LABELS.index(c[-2].lower())] > .1):
            c = c[-2].lower()
            strength = float(row[LABELS.index(c)])
        # In older books the small rounded epsilon and membership
        # can use the same type. Only disambiguate in operand position.
        if (c == r"\in" and labels and (labels[-1] in _notation.SIGNS
                or labels[-1].isdigit() and len(labels)+1 == len(boxes))
                and h <= .62*height and (row[LABELS.index(r"\epsilon")] >= .015
                                          or w <= h and len(labels)+1 == len(boxes)
                                          or w <= h and len(labels)+2 == len(boxes)
                                          and boxes[-1][3]-boxes[-1][1] <= .22*height
                                          and boxes[-1][1] >= top+.5*height)):
            c, strength = r"\epsilon", min(.98, strength+float(row[LABELS.index(r"\epsilon")]))
        labels.append(c)
        strengths.append(strength)
    _norm_bars(labels, strengths, boxes, data, height)
    _function_case(labels, strengths, boxes, data, height, fragment=fragment)
    _baseline_case(labels, strengths, boxes, data)
    if "." in labels and "," in labels:
        # A low ellipsis between two operators may have one damaged
        # dot. Check all three baselines and the alternative dot score.
        for i in range(1, len(labels)-3):
            marks = labels[i:i+3]
            if (labels[i-1] in ("+", "-") and labels[i+3] in ("+", "-")
                    and marks.count(".") == 2 and "," in marks):
                j = i+marks.index(",")
                if (data[boxes[j]][0][LABELS.index(".")] >= .20 and
                        all(abs(b-boxes[j][3]) <= .06*height and b-y <= .26*height
                            for _, y, _, b in boxes[i:i+3])):
                    labels[j], strengths[j] = ".", min(.97, strengths[j]+float(data[boxes[j]][0][LABELS.index(".")]))
    # A rounded epsilon with its own subscript can look like membership.
    # An index below the baseline rules out an ordinary right operand.
    for i in range(1, len(labels)-1):
        # A comma between slanted figures can fit entirely inside the
        # preceding figure's width. Require a separate, low narrow stroke
        # below both neighbours. A decimal point stays on the baseline.
        if labels[i-1].isdigit() and labels[i+1].isdigit() and labels[i] != ".":
            x, y, r, b = boxes[i]
            if (y >= top+.57*height and b >= max(boxes[i-1][3], boxes[i+1][3])+.045*height
                    and .14*height <= b-y <= .33*height and b-y >= 1.2*(r-x)):
                labels[i], strengths[i] = ",", .99
        if (labels[i] == r"\in" and labels[i-1].isdigit() and labels[i+1].isdigit()
                and boxes[i+1][1] > boxes[i][1]+.08*height
                and boxes[i+1][3] > boxes[i][3]+.10*height
                and boxes[i+1][3]-boxes[i+1][1] < .85*(boxes[i-1][3]-boxes[i-1][1])):
            labels[i] = r"\epsilon"
    # A worn comma may resemble a full stop. Recover a separator only
    # inside a list with two other commas and matching adjacent bases.
    if labels.count(",") >= 2:
        for i in range(2, len(labels)-1):
            if (labels[i] == "." and labels[i-2] == labels[i+1] and _notation._letter(labels[i+1])
                    and boxes[i][3]-boxes[i][1] > .27*height):
                labels[i] = ","
    return labels, strengths, top, height


def _dotted_index(labels, strengths, levels, boxes, data, matched):
    """Resolve a faint dot using another i printed on the same baseline."""
    for j, char in enumerate(labels):
        if char != "i" or levels[j] not in ("_", "^") or strengths[j] < .97:
            continue
        _, y, _, b = boxes[j]
        h = b-y
        for i in range(1, len(labels)):
            if (i in matched or levels[i-1] or not _notation._letter(labels[i-1])
                    or not (labels[i] == r"\iota" and levels[i] == levels[j]
                            or labels[i] == "i" and not levels[i])):
                continue
            x, t, right, bottom = boxes[i]
            if h < 10 or abs(bottom-b) > .10*h or abs(t-y) < .23*h:
                continue
            # A high threshold can drop the dot. A low one can join it
            # to stray ink above. Require a separate, confident cut at
            # the correct height, over the same stem, before changing it.
            for box, (row, _) in data.items():
                a, top, r, end = box
                if (max(abs(x-a), abs(right-r), abs(end-bottom)) <= .08*h and abs(top-y) <= .10*h
                        and row[LABELS.index("i")] >= .97):
                    labels[i], strengths[i] = "i", float(row[LABELS.index("i")])
                    boxes[i], levels[i] = box, levels[j]
                    break


def _serial_indices(labels, strengths, levels, boxes, data, matched):
    """Use a numbered series to check repeated bases and ambiguous indices."""
    if levels is None:
        return
    for i, first in enumerate(labels[:-8]):
        if (levels[i:i+9] != ["", "_", "", "_", "", "", "", "", "_"]
                or labels[i+1] != "1" or labels[i+3:i+7] != ["2", ".", ".", "."]):
            continue
        # A broken loop on a small letter may be clearer after the
        # ellipsis. Require two independent alternatives of the same
        # size, and never change a known book glyph.
        end = labels[i+7]
        if (end not in _notation._LETTERS or strengths[i+7] < .95 or first == end
                or labels[i+2] != first or not _notation._letter(first)
                or not _notation._letter(labels[i+8]) or matched.intersection((i, i+2))):
            continue
        x, y, r, b = boxes[i+7]
        index = LABELS.index(end)
        for j in (i, i+2):
            a, t, u, v = boxes[j]
            alt = float(data[boxes[j]][0][index])
            if (alt < .20 or strengths[j]+alt < .95 or abs(u-a-(r-x)) > .18*(r-x)
                    or max(abs(t-y), abs(v-b)) > .15*(b-y)):
                break
        else:
            for j in (i, i+2):
                labels[j], strengths[j] = end, strengths[i+7]
    for i in range(1, len(labels)-2):
        if i in matched or levels[i] != "_" or labels[i] not in ("l", "I") or not _notation._letter(labels[i-1]):
            continue
        j = i + (2 if labels[i+1] == "," else 1)
        if (j+1 >= len(labels) or labels[j] != labels[i-1] or levels[j] or levels[j+1] != "_"
                or labels[j+1] != "2"):
            continue
        pair = (i >= 2 and labels[i+1] == "," and j+2 < len(labels)
                and _notation.OPEN.get(labels[i-2]) == labels[j+2])
        if not pair and labels[j+2:j+5] != ["."]*3 and labels[j+2:j+6] != [","]+["."]*3:
            continue
        row = data[boxes[i]][0]
        digit = float(row[LABELS.index("1")])
        if digit > (.05 if pair else .01) and digit+strengths[i] > .85:
            labels[i], strengths[i] = "1", min(.99, digit+strengths[i])


def _unit_operand(labels, strengths, levels, boxes, data, matched, digits=None):
    """Resolve ambiguous upright strokes in arithmetic, leaving names like ln intact."""
    if levels is None:
        return
    operators = {"+", "-", "=", "<", ">", r"\leq", r"\geq", r"\pm", r"\mp"}
    for i, label in enumerate(labels):
        if label not in ("l", "1") or levels[i]:
            continue
        if (label == "1" and i in matched and i+1 < len(labels) and levels[i+1] == "_"
                and "I" in labels and boxes[i] in data):
            # The book's small 1 can resemble a capital I after fitting
            # both to the same canvas. Check for a second full-size I.
            _, y, _, b = boxes[i]
            capital = data[boxes[i]][0][LABELS.index("I")]
            if capital >= .95 and any(c == "I" and not levels[j] and max(abs(y-t), abs(b-end)) <= .1*(b-y)
                                      for j, (c, (_, t, _, end)) in enumerate(zip(labels, boxes, strict=True))):
                labels[i], strengths[i] = "I", float(capital)
                matched.discard(i)
                continue
        left = labels[i-1] if i else None
        right = labels[i+1] if i+1 < len(labels) else None
        alone = (left in operators and (right is None or right in operators | _notation.CLOSE | _notation.PUNCT)
                 or left in _notation.OPEN and right in ("+", "-"))
        score = digits.get(boxes[i]) if digits else None
        if not (alone or score) or (i in matched and not score):
            continue
        row = data[boxes[i]][0]
        one = float(row[LABELS.index("1")])
        stem = float(row[LABELS.index("l")])
        if score:
            learned, strength = score
            # A digit at the same height makes a number much more
            # likely than a variable immediately followed by a digit.
            adjacent = ((left in operators or left in _notation.OPEN or left and left.isdigit())
                        and right and right.isdigit() and not levels[i+1])
            if (adjacent or alone and (learned >= .86 or one >= .90 and learned >= .65)):
                labels[i], strengths[i] = "1", max(learned, strength)
                matched.add(i)
                continue
        if alone and i not in matched and one >= .15 and stem >= .02 and one + stem >= .93:
            labels[i], strengths[i] = "1", min(.97, one+stem)


class PrintReader:
    """Read an entire crop using a vote over independently segmented views."""

    def __init__(self):
        self.model = GlyphModel()
        self.variants = _variants.VariantReader()

    def candidates(self, image, book=None, *, ink=None):
        if ink is None:
            ink = _normalize(image)
        if ink is None:
            return
        under_bar = _overline(ink)
        if under_bar is not None:
            ink = under_bar
        cache = {}
        for labels, levels, boxes, strengths, votes, _, _ in self.runs(ink, book):
            top = min(b[1] for b in boxes)
            height = max(b[3] for b in boxes)-top
            text = _notation.compose(labels, levels, boxes, top, height)
            if text:
                if book is None and (styled := self.variants.styled(labels, levels, boxes, ink, cache)):
                    text = _notation.compose(styled, levels, boxes, top, height) or text
                # The long evaluation bar is visually close to a capital
                # I. Its full-height stroke and lowered relation agree.
                if "|_{" in text and labels.count("|") == 1:
                    i = labels.index("|")
                    x, y, r, b = boxes[i]
                    if (ink[y:b, x:r] > 100).mean() > .53:
                        strengths[i] = max(.96, strengths[i])
                if under_bar is not None:
                    text = r"\overline{" + text + "}"
                yield text, strengths, votes

    def runs(self, ink, book=None, *, fragment=False):
        """Return glyphs and positions before checking the complete expression.

        A display can have a single figure in a fraction, or a run of
        letters ending in an operator. Its enclosing layout checks those.
        """
        views = _views(ink, refine=True)
        data = _classify(self.model, ink, views)
        _division_strokes(self.model, ink, data)
        _repair(self.model, ink, views, data, fragment=fragment)
        _unjoin(self.model, ink, views, data, fragment=fragment)
        if book is not None and not fragment:
            book._layers.recover_pairs(book, ink, views, data)
        _faint_power(self.model, ink, views, data)
        marks = _slashed(self.model, ink, views, data)
        marks.update(_stacked(self.model, ink, views, data))
        digits = {} if book is not None and not fragment else None
        if book is not None:
            # Also compare the stems of accents, but skip unused cut
            # proposals, especially on noisy or tightly kerned pages.
            selected = {box: data[box] for boxes in views for box in boxes}
            selected.update((stem, data[stem]) for _, _, stem in marks.values())
            uncertain = None if fragment else {}
            if fragment:
                adapted = book._adapt(ink, selected, None)
            else:
                adapted = book._adapt(ink, selected, uncertain, digits=digits)
        for boxes, votes in views.items():
            if not boxes or len(boxes) == 1 and not fragment:
                continue
            decoded = _read_glyphs(boxes, data, fragment=fragment, ink=ink)
            if decoded is None:
                continue
            labels, strengths, top, height = decoded
            # Single pixels broken off a script may resemble a full stop.
            # Measure ink area relative to the line, allowing real ellipses.
            if labels[-1] == "." and len(labels) >= 2 and labels[-2] != ".":
                x, y, end, stop = boxes[-1]
                if ink[y:stop, x:end].sum() < .0035*255*height**2:
                    continue
            positions = list(boxes)
            for i, box in enumerate(boxes):
                if box in marks:
                    mark, score, stem = marks[box]
                    if mark.isdigit():
                        if not i:
                            continue
                        if LABELS[data[box][0].argmax()] in ("i", "j"):
                            if boxes[i-1][2]-box[0] < .20*(box[2]-box[0]):
                                continue
                        else:
                            # A loose dot between a letter and a clearly
                            # lowered figure must not raise the whole figure.
                            _, y, _, b = boxes[i-1]
                            if not (_notation._letter(labels[i-1]) and box[1] >= y and
                                    stem[1] >= y+.42*(b-y) and stem[3] >= b+.12*(b-y)):
                                continue
                            positions[i] = stem
                    labels[i], strengths[i] = mark, score
            matched = set()
            if book is not None:
                for i, box in enumerate(boxes):
                    if box in marks:
                        stem = marks[box][2]
                        if stem in adapted and stem != box and not fragment:
                            label, score = adapted[stem]
                            if marks[box][0].isdigit():
                                if labels[i] == label:
                                    matched.add(i)
                                continue
                            if labels[i].endswith("{" + label + "}"):
                                matched.add(i)
                            elif score >= .90 and _notation._letter(label):
                                labels[i] = labels[i].split("{")[0] + "{" + label + "}"
                                strengths[i] = score
                                matched.add(i)
                        continue
                    if box not in adapted:
                        continue
                    label, score = adapted[box]
                    if fragment and labels[i] != label:
                        # A numerator may have only one glyph. Require
                        # compatible type and two votes, or a very weak
                        # reading with several independent ink matches.
                        old = _proportions._shape(labels[i])
                        if old in (None, "delimiter") or strengths[i] >= .98:
                            continue
                        shared, feat = data[box]
                        same = old == _proportions._shape(label)
                        prob = shared[LABELS.index(label)]
                        agrees = strengths[i] < .90 and score >= .89 and same and prob >= .06
                        if not agrees:
                            x, y, r, b = box
                            if (strengths[i] >= .70 and (not same or prob < .03) or not _notation._letter(label)
                                    or not book._consistent_ink(ink[y:b, x:r], feat, label)):
                                continue
                    if labels[i] in ("'", ".", ",") and score < .94:
                        continue
                    if label != labels[i] and strengths[i] >= .98:
                        # Capital sigma and pi can have the same silhouette
                        # as a large operator in another mathematical role.
                        if (score < .925 or {label, labels[i]} in ({r"\sum", r"\Sigma"}, {r"\prod", r"\Pi"})):
                            continue
                    labels[i] = label
                    strengths[i] = max(score, strengths[i]) if LABELS[data[box][0].argmax()] == label else score
                    matched.add(i)
                if uncertain:
                    book._confirm_pairs(labels, strengths, boxes, matched, uncertain)
            measured = set() if book is not None else None
            boxes = positions
            levels = _notation.roles(labels, boxes, top, height,
                                     layout=book._layout if book is not None and (not fragment or matched) else None,
                                     measured=measured)
            if levels:
                _short_letter(labels, strengths, levels, boxes, data, matched,
                              book._layout if book is not None else None)
                if "i" in labels and (r"\iota" in labels or labels.count("i") > 1):
                    _dotted_index(labels, strengths, levels, boxes, data, matched)
            _serial_indices(labels, strengths, levels, boxes, data, matched)
            _unit_operand(labels, strengths, levels, boxes, data, matched, digits)
            if book is not None and not fragment:
                if not levels or not set(levels) <= book.roles:
                    continue
                if not book._supports(labels, levels, strengths, matched, measured):
                    continue
            yield labels, levels, boxes, strengths, votes, data, matched

    def read(self, image, book=None, *, hint=""):
        from . import _print_layout

        ink = _normalize(image)
        if ink is not None and (inside := _quoted_span(ink)):
            # A quoted relation needs the same reading at two sizes.
            # Keep both text marks, so the caller can place them outside
            # the math delimiters without treating either one as a prime.
            left, right = inside
            crop = image.crop((left, 0, right, image.height))
            inner = self._vote(crop, None)
            if inner and inner[1] >= .94 and re.search(r"[<=>]|\\(?:[lg]eq|in|to)\b", inner[0]):
                size = max(6, round(.72*crop.width)), round(.72*crop.height)
                other = self._vote(crop.resize(size, Image.Resampling.LANCZOS), None)
                if other and other[0] == inner[0] and other[1] >= .90:
                    return ("‘"+inner[0]+"’", min(inner[1], other[1])) if book is None else None
        if ink is not None and (stacked := _print_layout.inline(ink, self)):
            # Book references describe flat glyph runs. Defer stacked
            # expressions to the normal reader so the book cannot turn a
            # radical into a V and an accent, or claim an unreviewed match.
            return stacked if book is None else None
        answer = self._vote(image, book, ink=ink, hint=hint)
        if (ink is not None and 15 <= image.height <= 28 and image.height <= image.width <= 900
                and (answer is None or answer[1] < .88)):
            # At a low pitch an index and the following stem can share
            # one column. Recalculate the cuts on the interpolated edge.
            # Below 15 pixels there may be too little original ink to
            # distinguish an index from punctuation. Preserve small
            # primes already present in an independent reading.
            size = image.width*2, image.height*2
            large = self._vote(image.convert("L").resize(size, Image.Resampling.LANCZOS), book, hint=hint)
            if (large and large[1] >= .955 and hint.count("'") <= large[0].count("'")
                    and any(mark in large[0] for mark in ("_", "^", "=", "<", ">"))):
                # Do not settle an existing disagreement with a single
                # enlarged cut of a simple pair.
                if (not answer or large[0] == answer[0] or
                        len(re.findall(r"[_^=+<>]", large[0])) >= 2):
                    return large
        if ink is not None and not answer:
            row = _interline(ink)
            if row is not None:
                clear = self._vote(image, book, ink=row, hint=hint)
                if clear and clear[1] >= .95 and "=" in clear[0]:
                    return clear
        # Native bilevel scans can keep the same tiny bridge between letters
        # at every threshold. Repeat at a second pitch to expose it.
        if (image is not None and 30 <= image.height <= 180 and 6 <= image.width <= min(1800, 24*image.height)
                and (answer is None or answer[1] < .88)):
            size = max(6, round(image.width*24/image.height)), 24
            small = self._vote(image.convert("L").resize(size, Image.Resampling.LANCZOS), book, hint=hint)
            if (small and small[1] < .94 and "=" in small[0]
                    and (not answer and small[1] >= .55 and "^" in small[0]
                         or answer and answer[0] != small[0] and small[1] >= .90)):
                # A cut which is only one pixel wide may be supported by a
                # single threshold. Require a second complete equation at
                # a different pitch before relying on such a weak vote.
                size = max(6, round(image.width*28/image.height)), 28
                other = self._vote(image.convert("L").resize(size, Image.Resampling.LANCZOS), book, hint=hint)
                if other and other[0] == small[0] and other[1] >= (.91 if answer else .95):
                    small = other if not answer else (other[0], min(small[1], other[1]))
                    if answer and book is None:
                        return small
            if small and small[1] >= .94:
                # When the book match exists only at the smaller pitch,
                # check that downsampling did not erase a distinguishing
                # stroke. Abstain on a stronger native contradiction.
                if book is not None:
                    native = self._vote(image, None)
                    if (native and native[0] != small[0]
                            and (native[1] >= max(.975, small[1])
                                 or native[1] >= .95 and r"\ast" in native[0] and r"\ast" not in small[0])):
                        return answer
                return small
        return answer

    def _vote(self, image, book, *, ink=None, hint=""):
        votes = {}
        for text, strengths, levels in self.candidates(image, book, ink=ink):
            quality = .65*sum(strengths)/len(strengths) + .35*min(strengths)
            group = votes.setdefault(text, {})
            for threshold in levels:
                group[threshold] = max(group.get(threshold, 0), quality)
        if not votes:
            return None

        def rank(text):
            scores = sorted(votes[text].values(), reverse=True)
            confidence = .6*scores[0]+.4*(scores[1] if len(scores) >= 2 else 0)
            # Prefer wider threshold support on close votes. A small full
            # stop will often disappear at a slightly different cutoff.
            support = .015*min(5, len(scores))
            if book is not None:
                support += .004*max(0, len(scores)-5)
            if "''" in text and len(scores) >= 5:
                support += .02
            if text.endswith((".", ",")) and text[:-1] in votes:
                support += .045
                # The last mark can disappear at high ink cutoffs. A
                # broad majority of cuts with exactly the same base
                # supplies further evidence for keeping punctuation.
                if len(scores) >= max(6, 1.5*len(votes[text[:-1]])):
                    support += .03
            if re.search(r"\d,\d", text) and text.replace(",", "") in votes and len(scores) >= 2:
                support += .035
            # Prefer a complete index over an otherwise identical
            # reading where it has been swallowed by the base.
            if len(scores) >= 2:
                plain = re.sub(r"[_^]\{[a-zA-Z0-9]\}", "", text)
                if plain != text and plain in votes:
                    support += .04
            return confidence + support, min(1., confidence), text

        ranked = sorted(map(rank, votes), reverse=True)
        quality, score, text = ranked[0]
        if book is not None:
            if score < .83 or (len(ranked) > 1 and ranked[1][0] > quality-.02):
                return None
        elif len(ranked) > 1:
            # A star touching a round base may resemble a single Greek
            # letter. Prefer the separated cut only when the sequence
            # reader also saw the same base with a raised mark.
            if hint and "^{" in hint and ("^" not in text or r"^{\ast}" in text):
                raised = hint.split("^{", 1)[0].strip() + r"^{\ast}"
                for _, strength, candidate in ranked:
                    if (candidate.rstrip(".,;") == raised and strength >= max(.965, score-.02)
                            and len(votes[candidate]) >= 2):
                        return candidate, strength
            # A tiny index and the following comma may fuse into one
            # convincing letter. An independent sequence reading of the
            # same base and index can confirm a close, complete split.
            if hint and re.search(r"_\{[a-zA-Z0-9]\}$", hint) and text.endswith("}"):
                base = hint.rsplit("_", 1)[0]
                if (text != hint and text.startswith(base)
                        and re.fullmatch(r"_\{(?:[a-zA-Z0-9]|\\[a-zA-Z]+)\}", text[len(base):])):
                    for _, strength, candidate in ranked[1:]:
                        if (candidate == hint+"," and strength >= max(.91, score-.06)
                                and len(votes[candidate]) >= 2):
                            return candidate, strength
            # At nearly equal confidence count the views that reproduce
            # that confidence. A thin arch can break into a prime and a
            # separate raised stem at only the darkest thresholds.
            def consistent(item):
                _, confidence, reading = item
                return sum(s >= confidence-.005 for s in votes[reading].values())

            close = (item for item in ranked if item[0] >= quality-.001)
            _, score, text = max(close, key=consistent)
        return text, score
