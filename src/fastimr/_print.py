"""Read short, separated runs of printed math using glyphs and their positions."""
from pathlib import Path
import re

import numpy as np
from PIL import Image

from . import _alphabet, _engine, _notation, _special, _spatial
from ._print_segments import _bands, _cuts, _normalize, _overline, _underlined, _views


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
        pixels = np.stack([_engine.fit_glyph(ink) for ink in images])[:, None]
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


def _joins(boxes, height):
    for a, b in zip(boxes, boxes[1:]):
        x, y, r, d = a
        u, v, end, stop = b
        if (u-r <= max(1, .075*height)
                and min(d, stop)-max(y, v) >= .63*min(d-y, stop-v)
                and (u < r or min(r-x, end-u) <= .42*height)
                and max(d-y, stop-v) >= .25*height
                and end-x <= 1.86*max(d-y, stop-v)):
            # A prime sits entirely above the midline of the main letter.
            if (min(d-y, stop-v) < .6*max(d-y, stop-v)
                    and max(d, stop)-min(d, stop) > .33*height):
                continue
            yield a, (x, min(y, v), end, max(d, stop))


def _repair(model, ink, views, data):
    """Reunite broken type only with evidence from the whole glyph."""
    possible = {boxes: dict(_joins(boxes, len(ink))) for boxes in views}
    missing = {box for choices in possible.values() for box in choices.values() if box not in data}
    data.update(_classify(model, ink, [missing]))
    for boxes, options in possible.items():
        fixed = []
        skip = False
        for j, box in enumerate(boxes):
            if skip:
                skip = False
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
                # A crack down the middle of a small zero can turn its
                # halves into parentheses or commas.
                zero = (LABELS[i] == "0" and row[i] > .97
                        and min(bottom, end)-max(top, y) >= .82*max(bottom-top, end-y))
                if zero or (not index and row[i] > .92 and LABELS[i].isalpha()
                            and LABELS[right.argmax()] not in ("'", ",")):
                    box = union
                    skip = True
            fixed.append(box)
        if 2 <= len(fixed) < len(boxes):
            views.setdefault(tuple(fixed), set()).update(views[boxes])


def _unjoin(model, ink, views, data):
    """Require a matching delimiter or a visible shift to an index."""
    # A trailing comma can touch the top of a subscript, producing
    # a convincing single glyph. Only try this below the baseline.
    tails = {boxes[-1] for boxes in views if len(boxes) > 1
             and boxes[-1][1] > .43*len(ink) and boxes[-1][3] > .84*len(ink)}
    options = {box: list(_cuts(ink, box)) for box in dict.fromkeys(b for v in views for b in v)
               if (box in tails or data[box][0].max() < .90
                   or LABELS[data[box][0].argmax()] == _notation.OTHER)}
    missing = {part for cuts in options.values() for pair in cuts for part in pair if part not in data}
    if not any(options.values()):
        return
    data.update(_classify(model, ink, [missing]))
    for boxes, votes in list(views.items()):
        labels = [LABELS[data[b][0].argmax()] for b in boxes]
        fixed = []
        for box in boxes:
            best, chosen = .87, [box]
            for a, b in options.get(box, ()):
                u, v = data[a][0], data[b][0]
                score = min(u.max(), v.max())
                if score <= best:
                    continue
                left, right = LABELS[u.argmax()], LABELS[v.argmax()]
                h = box[3]-box[1]
                if box in tails and box == boxes[-1] and right == "," and _notation._letter(left):
                    valid = (score >= .96 and a[1]-b[1] >= .26*h and a[3]-b[3] >= .32*h
                             and b[3]-a[1] <= .26*h and b[2]-b[0] <= .65*(a[2]-a[0]))
                elif data[box][0].max() >= .90 and LABELS[data[box][0].argmax()] != _notation.OTHER:
                    continue
                elif left in _notation.OPEN and _notation._letter(right):
                    valid = labels.count(_notation.OPEN[left]) > labels.count(left)
                elif _notation._letter(left) and right == ",":
                    valid = ("," in labels and b[1] > a[1]+.45*h and b[3] > a[3] and score >= .95)
                elif _notation._letter(left) and right in _notation.CLOSE:
                    valid = any(label in _notation.OPEN and _notation.OPEN[label] == right for label in labels)
                else:
                    shifted = (abs(a[1]-b[1]) >= .24*h and abs(a[3]-b[3]) >= .24*h
                               and min(a[3], b[3])-max(a[1], b[1]) <= .26*h)
                    low = (score >= .965 and b[3]-a[3] >= max(2, .14*h) and b[1]-a[1] >= .095*h
                           and b[2]-b[0] <= .9*(a[2]-a[0]))
                    valid = _notation._letter(left) and right.isdigit() and (shifted or low)
                if valid:
                    best, chosen = score, [a, b]
            fixed.extend(chosen)
        if len(boxes) < len(fixed) <= 40:
            views.setdefault(tuple(fixed), set()).update(votes)


def _stacked(model, ink, views, data):
    parts = {box: bands for box in dict.fromkeys(b for boxes in views for b in boxes)
             if (bands := _bands(ink, box))}
    missing = {box for _, *pair in parts.values() for box in pair if box not in data}
    data.update(_classify(model, ink, [missing]))
    marks = {}
    for box in dict.fromkeys(b for boxes in views for b in boxes):
        score = data[box][0]
        label = LABELS[score.argmax()]
        if label in ("<", ">") and _underlined(ink, box):
            marks[box] = (r"\geq" if label == ">" else r"\leq"), float(score.max()), box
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
        if c in ("i", "j", "I", "J", "l") or not _notation._letter(c) or last[i] < .68:
            continue
        if kind == "dot" and (first[LABELS.index(".")] < .9
                              or LABELS[data[box][0].argmax()] in ("i", "j")):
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


def _read_glyphs(boxes, data):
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
        if c in (",", "'") and y >= top+.47*height and h <= .4*height and w <= .27*height:
            c = ","
        elif (y >= top+.47*height and h <= .335*height and w <= .235*height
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
    # A rounded epsilon with its own subscript can look like membership.
    # An index below the baseline rules out an ordinary right operand.
    for i in range(1, len(labels)-1):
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


def _serial_indices(labels, strengths, levels, boxes, data, matched):
    """Use a visible numeric sequence to break a tie between 1, l and I."""
    if levels is None or labels.count(".") < 3:
        return
    for i in range(1, len(labels)-2):
        if i in matched or levels[i] != "_" or labels[i] not in ("l", "I") or not _notation._letter(labels[i-1]):
            continue
        j = i + (2 if labels[i+1] == "," else 1)
        if (j+1 >= len(labels) or labels[j] != labels[i-1] or levels[j] or levels[j+1] != "_"
                or labels[j+1] != "2" or labels[j+2:j+5] != ["."]*3 and labels[j+2:j+6] != [","]+["."]*3):
            continue
        row = data[boxes[i]][0]
        digit = float(row[LABELS.index("1")])
        if digit > .01 and digit+strengths[i] > .85:
            labels[i], strengths[i] = "1", min(.99, digit+strengths[i])


class PrintReader:
    """Read an entire crop using a vote over independently segmented views."""

    def __init__(self):
        self.model = GlyphModel()

    def candidates(self, image, book=None):
        ink = _normalize(image)
        if ink is None:
            return
        under_bar = _overline(ink)
        if under_bar is not None:
            ink = under_bar
        views = _views(ink, refine=True)
        data = _classify(self.model, ink, views)
        _repair(self.model, ink, views, data)
        _unjoin(self.model, ink, views, data)
        marks = _stacked(self.model, ink, views, data)
        if book is not None:
            # Also compare the stems of accents, but skip unused cut
            # proposals, especially on noisy or tightly kerned pages.
            selected = {box: data[box] for boxes in views for box in boxes}
            selected.update((stem, data[stem]) for _, _, stem in marks.values())
            adapted = book._adapt(ink, selected)
        for boxes, votes in views.items():
            if len(boxes) < 2:
                continue
            decoded = _read_glyphs(boxes, data)
            if decoded is None:
                continue
            labels, strengths, top, height = decoded
            # Single pixels broken off a script may resemble a full stop.
            # Measure ink area relative to the line, allowing real ellipses.
            if labels[-1] == "." and labels[-2] != ".":
                x, y, end, stop = boxes[-1]
                if ink[y:stop, x:end].sum() < .0035*255*height**2:
                    continue
            for i, box in enumerate(boxes):
                if box in marks:
                    mark, score, stem = marks[box]
                    if mark.isdigit() and (not i or boxes[i-1][2]-box[0] < .20*(box[2]-box[0])):
                        continue
                    labels[i], strengths[i] = mark, score
            matched = set()
            if book is not None:
                for i, box in enumerate(boxes):
                    if box in marks:
                        stem = marks[box][2]
                        if stem in adapted and stem != box:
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
            levels = _notation.roles(labels, boxes, top, height)
            _serial_indices(labels, strengths, levels, boxes, data, matched)
            if book is not None:
                if not levels or not set(levels) <= book.roles:
                    continue
                if not book._supports(labels, levels, strengths, matched):
                    continue
            text = _notation.compose(labels, levels, boxes, top, height)
            if text:
                if under_bar is not None:
                    text = r"\overline{" + text + "}"
                yield text, strengths, votes

    def read(self, image, book=None):
        answer = self._vote(image, book)
        # Native bilevel scans can keep the same tiny bridge between letters
        # at every threshold. Repeat at a second pitch to expose it.
        if (image is not None and 30 <= image.height <= 180 and 6 <= image.width <= min(1800, 24*image.height)
                and (answer is None or answer[1] < .88)):
            size = max(6, round(image.width*24/image.height)), 24
            small = self._vote(image.convert("L").resize(size, Image.Resampling.LANCZOS), book)
            if small and small[1] >= .94:
                return small
        return answer

    def _vote(self, image, book):
        votes = {}
        for text, strengths, levels in self.candidates(image, book):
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
            # At nearly equal confidence count the views that reproduce
            # that confidence. A thin arch can break into a prime and a
            # separate raised stem at only the darkest thresholds.
            def consistent(item):
                _, confidence, reading = item
                return sum(s >= confidence-.005 for s in votes[reading].values())

            close = (item for item in ranked if item[0] >= quality-.001)
            _, score, text = max(close, key=consistent)
        return text, score


# The existing sequence reader is especially reliable on a single base
# and index. Strong layout or independent alphabet evidence is needed to
# replace it. The ungated path also runs on crops with surrounding prose.
_STYLE = re.compile(r"\\math(?:bb|cal|frak)\{[a-zA-Z]\}")
_GREEK = re.compile(r"\\(?:" + "|".join(sorted(x[1:] for x in _notation.GREEK)) + r")\b")
_RELATION = re.compile(r"[<>]|\\(?:[gl]eq|neq|in|notin|to|subset|supset|ll|gg|leftarrow|"
                       r"hook(?:left|right)arrow|Leftarrow|Leftrightarrow)\b")
_DISTINCT = re.compile(r"\\(?:[lc]dots|to|longrightarrow|rightarrow|ast|simeq|bar|dot|overline)\b")
_POSITION = re.compile(r"[_^]|[,;:!()+/=<>\[\]'-]|\\(?:[gl]eq|to|in|times)\b")
_NUMBER_GROUP = re.compile(r"\(\d+(?:\^\{\d+\}\d*)*\)[.,;]?")
_SPACING = re.compile(r"\\(?:[,;! :]|quad\b|left\b|right\b)")
_TRAILING = ".,;:?"
_STACK = re.compile(r"(\^\{[^{}]+\})(_\{[^{}]+\})")
_LETTER_PAIR = re.compile(r"[_^]\{(?:[a-zA-Z]|\\[a-zA-Z]+(?![a-zA-Z])\s*){2}\}")


# Preserve commands that cannot be represented by the glyph grammar,
# including operators qualified by a category and stacked arrow labels.
_SPECIALIZED = re.compile(
    r"\\(?:[lr]times|[a-zA-Z]*arrow|stackrel|mathbb|otimes|wedge|vee|oplus|cap|cup)(?![a-zA-Z])"
    r"|[_^]\{\\math|_\{[a-zA-Z],[a-zA-Z]\}"
)
_SIMPLE_INDEX = re.compile(r"(?<=[a-z])[_^]\{([a-zA-Z]|\\[a-zA-Z]+)\}")


def _same_ink(text):
    """Compare possible scripts after a lowercase base or a Greek command."""
    text = text.replace(r"\rightarrow", r"\to")
    return _SIMPLE_INDEX.sub(r"\1", text).lower()


def _script_count(text):
    return text.count("_") + text.count("^")


def _breaks_layout(old, new):
    """Protect whole calls, repeated variables, and already resolved indices."""
    if "'" not in new:
        primes = old.count("'") + old.count(r"\prime")
        if primes > 1 or (primes and re.fullmatch(r"[a-zA-Z]\^\{[a-zA-Z]\}", new)):
            return True
    if old.count("(") > new.count("(") and re.search(r"[a-zA-Z]\([a-zA-Z0-9]\)", old):
        return True
    if ":" in new and ":" not in old and r"\colon" not in old and not re.search(r"\\(?:[a-zA-Z]*arrow|to)\b", new):
        if re.search(r"[a-zA-Z]:[a-zA-Z]", new):
            return True
    if (re.search(r"[a-z][A-Z]", old) and re.search(r"[a-z]\^\{[A-Z]\}", new)
            and _script_count(new) > _script_count(old)):
        return True
    if re.search(r"\d", old) and re.sub(r"\\bar\{[a-zA-Z]\}", "#", new) == re.sub(r"\d", "#", old):
        return True
    if new.startswith("(") and re.fullmatch(r"[a-zA-Z]\([a-zA-Z](?:,[a-zA-Z])?\)[,;.]*", old):
        return True
    if (re.fullmatch(r"\([^()]+\)[,;.]*", old) and "(" not in new
            and not _DISTINCT.search(new) and (re.search(r"[+=<>]", old) or _RELATION.search(old))):
        return True
    # Subscripts i and j, or the same base at different indices, can
    # look different due to ink damage. Retain the consistent reading.
    if new.count("_") >= 2 and old.count("_") == new.count("_"):
        for pattern in (r"_\{([ij])\}", r"([a-zA-Z])_"):
            if (re.sub(pattern, "_", old) == re.sub(pattern, "_", new)
                    and len(set(re.findall(pattern, old))) < len(set(re.findall(pattern, new)))):
                return True
    if re.search(r"[_^]\{\w+\}\(", old) and ",(" in new and not _script_count(new):
        return True
    # Touching letters in an index can resemble a single Greek glyph.
    return bool(re.search(r"[_^]\{[A-Za-z0-9]{2}\}", old) and re.search(r"[_^]\{\\[a-zA-Z]+\}", new))


def _script_choice(old, new, score, repeated, styled):
    """A single base with one index is the sequence reader's strongest case."""
    if r"^{\ast}" in new or ("'" in new and score >= .97 and "^" not in new):
        return True
    if styled:
        suffix = new[styled.end():].rstrip(_TRAILING)
        previous = old[old.index("_" if "_" in old else "^"):].rstrip(_TRAILING)
        return score >= .885 and suffix == previous and (styled[0][-2].isupper() or suffix[2].isdigit())
    return score >= .96 and (repeated or "/" in new or "=" in new)


def _math_context(old, new, greek, styled):
    """A lowered letter after an ascender can be an ordinary word."""
    if greek >= 2 or re.search(r"[=(+]|\\partial", new):
        return True
    if styled and styled[0][-2].isupper() and _script_count(new):
        return True
    if greek and re.search(r"[_^]\{\d", new):
        return True
    return (bool(old) and bool(_engine.PAIR_TEXT.fullmatch(new.rstrip(_TRAILING)))
            and bool(_script_count(old) or new[-1] in _TRAILING))


def _accept(original, text, score, *, gated, alternatives=(), sequence=False):
    """Decide on a complete alternate reading, never splice two predictions."""
    old = "".join(_SPACING.sub("", original).split())
    new = "".join(text.split())
    if not new or score < .80 or new.startswith((r"\cdots", r"\ldots")):
        return False
    if _STACK.sub(r"\2\1", old) == _STACK.sub(r"\2\1", new):
        return False

    count = _script_count(new)
    repeated = count >= 2 or new.count("=") >= 2
    distinctive = _DISTINCT.search(text)
    relation = _RELATION.search(text)
    greek = len(_GREEK.findall(text))
    numbered = _NUMBER_GROUP.fullmatch(new)
    verified = gated or sequence
    is_list = "," in new.rstrip(_TRAILING)
    styled = _STYLE.match(new)
    rich = (repeated or distinctive or relation or numbered or is_list
            or re.search(r"['!?;/:\[\]|]|[_^]\{\w[+-]\w\}", new))
    if not rich and score < (.88 if styled else .92):
        return False
    if not gated:
        if not repeated and score < .89:
            return False
        if not rich and not _math_context(old, new, greek, styled):
            return False
    if not old:
        return True
    if _same_ink(old) == _same_ink(new) and not re.search(r"\)d[a-z]", new):
        return False
    if verified and _SPECIALIZED.search(original):
        return False
    if verified and old.count("\\") >= 2 and (r"\star" in old or old.count("'") > new.count("'")):
        return False
    if new.rstrip(_TRAILING) == old.rstrip(_TRAILING):
        if verified and old[-1] in _TRAILING and old.count("\\") >= 2:
            return False
        return new[-1] in _TRAILING and score >= .93
    if verified and old.count("\\") >= 2 and not (_STYLE.search(new) or distinctive):
        if (greek <= len(_GREEK.findall(original)) and not re.search(r"\([,_^]|[+=][_^]", old)):
            return False
    if (_LETTER_PAIR.search(original) and not count) or _breaks_layout(old, new):
        return False

    # An existing alternative to a weak script reading has independent
    # support from the sequence decoder. Keep the same index and role.
    old_pair = _engine.PAIR_TEXT.fullmatch(old.rstrip(_TRAILING))
    new_pair = _engine.PAIR_TEXT.fullmatch(new.rstrip(_TRAILING))
    if gated and alternatives and score >= .985 and new_pair:
        suffix = re.search(r"[_^]\{[^{}]+\}$", old)
        if suffix and new.endswith(suffix[0]) and new in ("".join(alt.split()) for alt in alternatives):
            return True
    if numbered and score >= .94:
        return True
    if re.fullmatch(r"\|[A-Za-z]\|[,.;]?", new) and old.isalpha() and score >= .90:
        return True
    if r"\prime" in old and "'" in new and (r"\to" in old or "=" in old) and not repeated:
        return False
    if r"\in" in new and "_" in old and "_" not in new:
        return False
    if relation and greek >= 2 and _GREEK.sub("@", old) == _GREEK.sub("@", new):
        return False

    # Strong visual evidence can restore a distinct alphabet or a
    # complete relation. Never infer a Greek letter from a lone argument.
    if score >= .98:
        if old_pair and new_pair and new_pair[1] in _notation.GREEK and old_pair[1] not in _notation.GREEK:
            return old_pair[1] == new_pair[1][1] and old_pair.groups()[1:] == new_pair.groups()[1:]
        if (greek > len(_GREEK.findall(original)) and (greek >= 2 or relation or is_list or count)
                and not _STYLE.match(old)):
            return True
        if is_list and new.count(",") >= 2:
            return True
        if relation and old.lower() != new.lower() and not _STYLE.search(new):
            return True
        if re.search(r"\\mathfrak\{[A-Z]\}[_^]\{\d+\}", new):
            return True
        if re.search(r"\)d[a-z]", new) and "_{" in old:
            return True
        if new.startswith(old) and re.fullmatch(r"[a-zA-Z]_\{\\[a-zA-Z]+\}[a-zA-Z]", new):
            return True
        if re.match(r"\\mathrm\{[A-Za-z]+\}\(", new) and "(" in old and new[new.index("("):] == old[old.index("("):]:
            return True

    if not rich and re.search(r"\\(?:mathbf|boldsymbol|mathbb|mathscr|mathit)\{", old):
        return False
    if old_pair:
        return _script_choice(old, new, score, repeated, styled)
    if score >= .98 and r"\mathcal" in old and not _STYLE.search(new) and "_" in new:
        return True
    if _STYLE.search(old) and _STYLE.search(new) and (not rich or is_list):
        return score >= .98 and (r"\mathfrak" in new and r"\mathfrak" not in old or new.count("^") > 1)
    if not rich and score >= .98 and (_STYLE.search(new) or r"\partial" in new or r"\mathrm" in old):
        return not _STYLE.search(new) or count > 0
    if count < _script_count(old) and not rich and r"\infty" not in old:
        return False
    if distinctive or re.search(r"\([,)_^]|[=+][_^]", old):
        return True
    if repeated and (score >= .93 or new.count("=") >= 2 or (count >= 3 and score >= .90)):
        return True
    if new.count("'") > old.count("'") and r"\prime" not in old and score >= .93:
        return True
    if "=" in new and ((r"\infty" in old and "(" in new) or (new.endswith("?") and score >= .95)):
        return True
    return (_POSITION.findall(old) != _POSITION.findall(new)
            and score >= .95 and (rich or any(c in new for c in "=+(") or len(old) <= 2))
