"""Read stacked print without flattening its numerator, limits or scripts."""

from dataclasses import dataclass
import re

import numpy as np
from PIL import Image

from . import _display, _notation, _print
from . import _print_fields as geometry
from ._print_segments import _runs


@dataclass
class Atom:
    text: str
    box: tuple[int, int, int, int]
    score: float
    level: str = ""


def inline(ink, reader):
    """Try a two-dimensional reading only for a visible rule and its operands."""
    h, w = ink.shape
    if h < 20 or w < .32*h:
        return
    mask = ink > 83
    _, edges = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    if not len(edges) or (edges[1::2]-edges[::2]).max() < max(8, .26*h):
        return
    marks = _display.components(mask)
    if not 3 <= len(marks) <= 72:
        return
    fields = geometry._separate_rules(marks)
    if not any(geometry.fraction(fields, m) or geometry.radical(fields, m)
               for m in fields if m.w >= 3*m.h or m.h >= .55*h):
        return
    result = Parser(255-ink, reader).recognize()
    if result:
        text, score, votes = result
        if votes >= 2 and score >= .90 and (r"\sqrt" in text or r"\frac{" in text):
            return text, float(score)


def _stacked_angle(first, second):
    """Distinguish a stacked comparison from side-by-side angles."""
    if ({first.text, second.text} != {"<", ">"} or first.level or second.level
            or min(first.score, second.score) < .92):
        return
    up, down = sorted((first, second), key=lambda a: a.box[1])
    x, y, r, b = up.box
    left, top, end, stop = down.box
    h = b-y
    if (h >= 6 and 0 <= top-b <= .38*h and .8*h <= stop-top <= 1.25*h
            and max(abs(left-x), abs(end-r)) < .18*(r-x)):
        text = r"\lessgtr" if up.text == "<" else r"\gtrless"
        return Atom(text, (min(x, left), y, max(r, end), stop), min(up.score, down.score))


def _placed(atoms):
    """Use a fraction's rule as its axis, even inside a raised exponent."""
    out = list(atoms)
    for i, part in enumerate(atoms):
        if not part.text.startswith(r"\frac{") or not i:
            continue
        _, t, _, b = part.box
        axis = (t+b)/2
        j = i-1
        if atoms[j].text in ("+", "-") and j:
            j -= 1
        base = atoms[j]
        if not _notation._letter(base.text) or base.level:
            continue
        _, y, end, stop = base.box
        h = stop-y
        aligns = lambda term: abs(term.box[1]+term.box[3]-2*axis) <= .51*h
        if (axis < y+.08*h and atoms[j+1].box[0]-end < .36*h
                and all(aligns(a) for a in atoms[j+1:i])):
            last = i+1
            if (i+2 < len(atoms) and atoms[i+1].text in ("+", "-")
                    and atoms[i+2].text.isdigit() and all(aligns(a) for a in atoms[i+1:i+3])):
                last = i+3
            for k in range(j+1, last):
                a = atoms[k]
                out[k] = Atom(a.text, a.box, a.score, "^")
            if i+1 < len(atoms) and last == i+1:
                a = atoms[i+1]
                x, t, r, b = a.box
                if (not a.level and (_notation._letter(a.text) or a.text.isdigit())
                        and 0 <= x-end <= .30*h and r <= part.box[2] and t >= y+.44*h
                        and stop <= b <= stop+.78*h and b-t <= .91*h):
                    out[i+1] = Atom(a.text, a.box, a.score, "_")
    return out


def _compose(atoms):
    if not atoms:
        return
    atoms = _placed(atoms)
    labels = [a.text for a in atoms]
    levels = [a.level for a in atoms]
    boxes = [a.box for a in atoms]
    top = min(b[1] for b in boxes)
    height = max(b[3] for b in boxes)-top
    for i, c in enumerate(labels):
        # A horizontal run can end with a minus just after an exponent.
        # Recover an infix sign on the next large operator's centre line.
        if (c in ("+", "-") and levels[i] and i+1 < len(labels)
                and labels[i+1].startswith((r"\sum_", r"\int_"))):
            _, y, _, b = boxes[i+1]
            if abs(boxes[i][1]+boxes[i][3]-y-b) <= .22*(b-y):
                levels[i] = ""
        # Older upright type can use a flat-topped n. A pi or a
        # product sign would normally stand taller than the s in sin.
        if (c in (r"\Pi", r"\prod") and i >= 2 and labels[i-2:i] == ["s", "i"]
                and i+1 < len(labels) and labels[i+1].startswith((r"\frac{", r"\sqrt{"))
                and not any(levels[i-2:i+2])):
            s, dot, last = boxes[i-2:i+1]
            h = s[3]-s[1]
            if (max(abs(s[j]-last[j]) for j in (1, 3)) <= .12*h
                    and s[1]-dot[1] >= .22*h and max(dot[0]-s[2], last[0]-dot[2]) < .4*h):
                labels[i] = "n"
        # Compare an argument with the x-height of its operator. The
        # descender of g in log can make an ordinary x look raised.
        if (levels[i] and i >= 3 and labels[i-3:i] == list("log") and _notation._letter(c)
                and abs(boxes[i][1]-boxes[i-2][1]) <= .10*height
                and abs(boxes[i][3]-boxes[i-2][3]) <= .10*height):
            levels[i] = ""
            if i+1 < len(labels) and labels[i+1] in ("+", "-"):
                levels[i+1] = ""
        if c in (r"\Sigma", r"\sum") and i+1 < len(labels):
            # A large sum may have its limits suppressed. An ordinary
            # factor on the math axis is not a superscript of Sigma.
            x, t, r, b = boxes[i]
            a, y, _, d = boxes[i+1]
            if (levels[i+1] == "^" and _notation._letter(labels[i+1])
                    and .18*(b-t) <= a-r <= .65*(b-t) and d-y <= .67*(b-t)
                    and .48*(b-t) <= d-t <= .84*(b-t)):
                labels[i], levels[i+1] = r"\sum", ""
        # A descender at the end of a roman function name can sit below
        # its neighbours without being a subscript (e.g. tg, ctg).
        if (levels[i] == "_" and c in _notation._DESCENDERS and i
                and i+1 < len(labels) and labels[i+1].startswith((r"\frac{", r"\sqrt{", "("))
                and -.12 <= (boxes[i][1]-boxes[i-1][1])/(boxes[i-1][3]-boxes[i-1][1]) <= .36
                and boxes[i][3]-boxes[i][1] > .90*(boxes[i-1][3]-boxes[i-1][1])
                and any("".join(labels[i+1-len(name):i+1]) == name
                        for name in _notation.FUNCTIONS | _notation._OPERATOR_NAMES)):
            levels[i] = ""
    if len(labels) >= 2 and labels[-1] == "," and not levels[-2] and (
            labels[-2].isdigit() or labels[-2] in _notation._LETTERS - _notation._DESCENDERS):
        # A period on a coarse scan can be taller than it is wide.
        # A comma needs a tail below a reliable baseline.
        _, y, _, b = boxes[-2]
        x, t, r, d = boxes[-1]
        if b-y >= 18 and d <= b+1 and d-t <= .30*(b-y) and d-t <= 1.55*(r-x):
            labels[-1] = "."
    if len(labels) >= 5 and labels[-1] == "," and labels[-2].startswith(r"\sqrt"):
        # A radical's hook can end well above the baseline. Two nearby
        # full-size factors are better guides to a thin vertical stop.
        pair = [a.box for a in atoms[-5:-3] if not a.level
                and a.text in _notation._LETTERS - _notation._DESCENDERS]
        if len(pair) == 2 and labels[-3] in _notation._RELATIONS:
            baseline = min(p[3] for p in pair)
            size = max(p[3]-p[1] for p in pair)
            x, t, r, b = boxes[-1]
            if (size >= 18 and x-pair[-1][2] <= 5*size and abs(pair[0][3]-pair[1][3]) <= .06*size
                    and abs(b-baseline) <= .08*size and max(r-x, b-t) <= .29*size):
                labels[-1] = "."
    for i in range(1, len(labels)-1):
        if labels[i] not in (".", ","):
            continue
        # A small centred product dot between neighbouring fractions.
        if labels[i+1].startswith(r"\frac{") or labels[i-1].startswith(r"\frac{"):
            left, y, right, b = boxes[i+1 if labels[i+1].startswith(r"\frac{") else i-1]
            x, t, r, d = boxes[i]
            if (abs(y+b-t-d) <= max(4, 1.15*(d-t)) and d-t <= max(.35*height, .20*(right-left))
                    and d-t <= 1.4*(r-x)):
                labels[i] = r"\cdot"
        elif (labels[i] == "." and labels[i-1].isdigit() and labels[i+1].isdigit()
              and not any(levels[i-1:i+2])):
            # Some printers also use a raised decimal point. Require
            # operator spacing on both sides and aligned numerals.
            a, dot, b = boxes[i-1:i+2]
            h = max(a[3]-a[1], b[3]-b[1])
            centre = (dot[1]+dot[3])/2
            if (min(dot[0]-a[2], b[0]-dot[2]) >= .24*h
                    and max(dot[2]-dot[0], dot[3]-dot[1]) <= .30*h
                    and max(abs(a[j]-b[j]) for j in (1, 3)) <= .14*h
                    and all(.29*h <= centre-p[1] <= .73*h for p in (a, b))):
                labels[i] = r"\cdot"
    return _notation.compose(labels, levels, boxes, top, height, field=True)


def _numbered(atoms):
    """Keep an equation number separated from a complete, stopped row."""
    if len(atoms) < 7 or atoms[-1].text != ")" or atoms[-1].level:
        return
    j = len(atoms)-2
    while j > 1 and atoms[j].text.isdigit() and not atoms[j].level:
        j -= 1
    if (not 3 <= len(atoms)-j <= 5 or atoms[j].text != "(" or atoms[j-1].text != "."
            or atoms[j-2].text.isdigit() and not atoms[j-2].level
            or any(a.level or a.score < .92 for a in atoms[j-1:])
            or not any(a.text == "=" and not a.level for a in atoms[:j])):
        return
    x, y, _, b = atoms[j].box
    if (x-atoms[j-1].box[2] < .29*(b-y) or abs(atoms[-1].box[3]-b) > .12*(b-y)
            or any(a.box[3]-a.box[1] < .6*(b-y) for a in atoms[j+1:-1])):
        return
    if body := _compose(atoms[:j]):
        return body+r"\quad"+"".join(a.text for a in atoms[j:])


def _aligned_end(atoms, equal):
    """Check a trailing equals sign against the two possible math axes."""
    x, y, r, b = atoms[-1].box
    left, top, end, stop = equal.box
    if not .80*(r-x) <= end-left <= 1.25*(r-x):
        return False
    if abs(top+stop-y-b) <= b-y:
        return True
    # In a tall, asymmetric fraction the first equals sign can be
    # aligned to the rule and the final one to the enclosing brackets.
    i = len(atoms)-2
    while i and atoms[i].level == "^":
        i -= 1
    if i < 3 or _notation.OPEN.get(atoms[i-2].text) != atoms[i].text:
        return False
    opening, ratio, closing = atoms[i-2:i+1]
    return (not ratio.level and ratio.text.startswith(r"\frac{") and end <= opening.box[0]
            and abs(ratio.box[1]+ratio.box[3]-top-stop) <= stop-top
            and all(a.box[3]-a.box[1] > 4*(b-y) and abs(a.box[1]+a.box[3]-y-b) <= b-y
                    for a in (opening, closing)))


def _continuation(atoms):
    """Keep a typeset continuation with independent evidence for the axis."""
    first = atoms[0]
    last = atoms[-1]
    # A parenthetical sentence in prose can finish with a display and
    # its closing punctuation. Require a complete equation before it,
    # and a tall closing parenthesis centred on the last fraction.
    if (len(atoms) >= 7 and last.text == "." and atoms[-2].text == ")"
            and atoms[-3].text.startswith(r"\frac{") and not any(a.level for a in atoms[-3:])
            and min(a.score for a in atoms[-2:]) >= .9
            and sum(a.text == "=" and not a.level for a in atoms) >= 2):
        x, y, _, b = atoms[-2].box
        _, t, r, d = atoms[-3].box
        if (b-y >= 32 and abs(t+d-y-b) <= .20*(b-y) and abs(x-r) < .4*(b-y)
                and (body := _compose(atoms[:-2]))):
            return body+")."
    # A row may also *end* in an equality continued below. Require a
    # complete equation, a real fraction and two matching baseline
    # equals signs. A cropped right operand alone is insufficient.
    if (len(atoms) >= 4 and first.text != "=" and last.text == "=" and not last.level
            and last.score >= .95 and any(a.text.startswith(r"\frac{") and not a.level
                                           for a in atoms)):
        x, y, r, b = last.box
        if r-x >= 1.65*(b-y) and any(
                a.text == "=" and not a.level and a.score >= .95 and _aligned_end(atoms, a)
                for a in atoms[1:-2]):
            if body := _compose(atoms[:-1]):
                return body + "="
    if (len(atoms) < 2 or first.text != "=" or first.level or first.score < .95
            or atoms[1].text in _notation._RELATIONS):
        return
    left, top, right, bottom = first.box
    # A fraction rule or a second equals sign on the same axis gives
    # independent evidence. Exclude raised fractions in exponents.
    if right-left < 1.65*(bottom-top) or not any(
            (a.text.startswith(r"\frac{") or a.text == "=" and a.score >= .95) and not a.level
            and abs(a.box[1]+a.box[3]-top-bottom) <= bottom-top for a in atoms[1:]):
        return
    if body := _compose(atoms[1:]):
        return "=" + body


def _unit_power(gray, numerator, digits, *, required=1):
    """Compare an ambiguous stem with figures in the same equation."""
    x, y, r, b = numerator
    h = b-y
    if not 10 <= h <= (23 if required == 1 else 40) or r-x > .44*h:
        return False

    def normalized(box):
        x, y, r, b = box
        image = Image.fromarray(255-gray[y:b, x:r]).resize((10, 20), Image.Resampling.BILINEAR)
        vector = np.asarray(image, dtype=np.float32).ravel()
        return vector / max(np.linalg.norm(vector), 1.e-6)

    matches = set()
    for digit in digits:
        a, t, e, stop = digit.box
        if (digit.score >= .95 and digit.box != numerator
                and abs(stop-t-h) <= .13*h and abs(e-a-r+x) <= .13*h
                and normalized(digit.box) @ normalized(numerator) >= .92):
            matches.add(digit.box)
            if len(matches) >= required:
                return True
    return False


def _literal(ink, left, top, reader, *, limit=False, book=None):
    """Score only complete cuts of a run between two layout elements."""
    h, w = ink.shape
    if w >= max(6, 4*h) and np.count_nonzero(ink >= 80) >= .53*ink.size and (ink >= 50).any(0).all():
        return [Atom("-", (left, top, left+w, top+h), .99)]
    if h < 9 and h >= .65*w and w <= 15:
        return [Atom("," if h >= 1.5*w else ".", (left, top, left+w, top+h), .96)]
    options = []
    for labels, levels, boxes, scores, votes, data, _ in reader.runs(ink, book, fragment=True):
        if not levels or _notation.OTHER in labels:
            continue
        # A limit is proposed only over a centred arrow. Prefer a valid
        # split through a touching "li" to a high-scoring ligature.
        if limit and ("".join(labels) not in ("lim", "1im", "Iim") or any(levels)):
            continue
        if any(a in _notation.OPEN and b in _notation.CLOSE for a, b in zip(labels, labels[1:])):
            continue
        # A blurred horizontal stroke can yield separate dots or
        # crosses. Prefer an intact sign over an invalid operator run.
        if any(a in ("+", "-") and b in ("+", "-") and not levels[i] and not levels[i+1]
               for i, (a, b) in enumerate(zip(labels, labels[1:]))):
            continue
        # A clipped fleck just below a terminal stop can create a second
        # dot. Keep the one on the baseline after a closed group. Never
        # shorten a horizontal ellipsis or a vertical colon.
        shadow = (len(labels) >= 5 and labels[-3] in _notation.CLOSE and labels[-2:] == [".", "."]
                  and labels.count(".") == 2 and max(boxes[-1][3]-boxes[-1][1],
                      boxes[-2][3]-boxes[-2][1]) <= .18*h and boxes[-1][1]-boxes[-2][3] >= .1*h
                  and 0 <= boxes[-1][0]-boxes[-2][2] <= .10*h and boxes[-1][3] >= boxes[-3][3]
                  and sum(not level and _notation._letter(c) and abs(b-boxes[-2][3]) <= .10*h
                          for c, level, (_, _, _, b) in zip(labels, levels, boxes, strict=True)) >= 2)
        if not shadow and re.search(r"(?<!\.)\.\.(?!\.)", "".join(labels)):
            continue
        # A detached foot on a lambda can look like a stop just before
        # an equals sign. Tiny serifs are not standalone large operators.
        flecks = [i for i, c in enumerate(labels[:-1])
                  if c == "." and (not i or labels[i-1] != ".") and labels[i+1] == "="]
        if any(not i or labels[i-1] not in _notation.PRIMES
               or max(boxes[i][2]-boxes[i][0], boxes[i][3]-boxes[i][1]) > .16*h for i in flecks):
            continue
        if any(c in (r"\sum", r"\prod", r"\int") and box[3]-box[1] < .45*h
               for c, box in zip(labels, boxes, strict=True)):
            continue
        tokens = []
        for i, (x, y, r, b) in enumerate(boxes):
            if i in flecks or shadow and i+1 == len(boxes):
                continue
            label = labels[i]
            score = scores[i]
            row = data[boxes[i]][0]
            if label == "." and i+1 < len(labels) and labels[i+1] == "-":
                # Faded start of a long minus sign on the same axis.
                a, t, e, d = boxes[i+1]
                if (e-a >= .75*h and d-t <= .14*h and 0 <= a-r <= .15*h and
                        2*(b-y) <= r-x <= .26*h and abs(t+d-y-b) <= .10*h):
                    continue
            if limit and i == 0:
                score = min(.99, sum(float(row[_print.LABELS.index(c)]) for c in "l1I"))
            elif (label == "[" and i and i+1 < len(labels) and "]" not in labels
                  and labels[i-1] in ("+", "-") and labels[i+1] in _notation._RELATIONS
                  and r-x < .36*(b-y) and b-y >= .7*h):
                # The short serifs of 1 can look like a square bracket.
                # A relation immediately after it rules out an opening.
                one = float(row[_print.LABELS.index("1")])
                if one >= .08 and one+score >= .92:
                    label, score = "1", min(.97, one+score)
            elif (label in ("1", "l") and (len(labels) == 1 or i+1 < len(labels)
                    and (labels[i+1] == "-" or labels[i+1].isdigit() and not levels[i+1])
                    or i > 0 and labels[i-1] in ("=", "+", "-")
                    or i >= 3 and labels[i-3:i] == ["."]*3 and label == "1") and r-x < .51*(b-y)):
                one, stem = float(row[_print.LABELS.index("1")]), float(row[_print.LABELS.index("l")])
                arithmetic = (0 < i < len(labels)-1 and labels[i-1] in ("+", "-")
                              and labels[i+1] in _notation.CLOSE)
                if one >= .10 and one+stem >= .94 or arithmetic and one >= .34 and one+stem >= .85:
                    label, score = "1", min(.97, one+stem)
            token = Atom(label, (x+left, y+top, r+left, b+top), score, levels[i])
            if label in ("<", ">") and tokens and (pair := _stacked_angle(tokens[-1], token)):
                tokens[-1] = pair
            else:
                tokens.append(token)
        strengths = [c.score for c in tokens]
        quality = .53*sum(strengths)/len(tokens) + .47*min(strengths)
        # At a low threshold a variable and its closing parenthesis
        # can merge into one ornate glyph. Prefer a complete argument
        # before the equality if a second segmentation found one.
        if (labels[-1] in _notation._RELATIONS and labels.count("(") > labels.count(")")
                and any(c.startswith(r"\math") for c in labels)):
            quality -= .13
        if any(c.text in ("<", ">") and c.box[3]-c.box[1] < .42*h
               and c.box[2]-c.box[0] >= 1.65*(c.box[3]-c.box[1]) for c in tokens):
            # A single diagonal at the bottom of a blurred angle can
            # be classified with high confidence in either direction.
            quality -= .12
        if len(tokens) == 1 and tokens[0].text.startswith(r"\math"):
            quality -= .03
        if labels.count("|") % 2:
            quality -= .08
        # A detached arm can itself get a near-perfect punctuation
        # score. Prefer a comparably good reading of the whole cross.
        if "+" in labels and any(
                (a == "+" and b in (".", "-") or b == "+" and a in (".", "-"))
                and _print._broken_cross(boxes[i], boxes[i+1])
                for i, (a, b) in enumerate(zip(labels, labels[1:]))):
            quality -= .09
        # A slanted fraction sitting in the index band with no
        # parent can be the tail of a failed cut through the base.
        if any(_notation._fraction(c) and not levels[i] and boxes[i][1] >= .36*h
               for i, c in enumerate(labels)):
            quality -= .15
        # Thresholding away even a very thin minus changes the formula.
        # Check for spans of unaccounted ink outside the selected boxes.
        missing = (ink > 56).any(axis=0)
        for x, _, r, _ in boxes:
            missing[x:r] = False
        if missing.sum() > 2 and any(b-a > max(2, .10*h) for a, b in _runs(missing)):
            if (len(labels) == 1 and missing.sum() > .2*w
                    and np.count_nonzero(ink[:, missing] > 70) > .09*np.count_nonzero(ink > 70)):
                continue
            quality -= .19
        options.append((quality+.015*min(len(votes), 5), tokens))
    if options:
        return max(options, key=lambda a: a[0])[1]


def _delimiter(mark):
    """Check both tips and the vertical stem or arc of a tall delimiter."""
    m = mark
    if m.h < 32 or not .1*m.h <= m.w <= .32*m.h:
        return
    strokes = [(y-m.top, (a+b-2*m.left)/(2*m.w)) for a, b, y in m.runs]
    bands = [[x for y, x in strokes if lo*m.h <= y < hi*m.h]
             for lo, hi in ((0, .18), (.37, .63), (.82, 1))]
    if not all(bands):
        return
    start, mid, stop = map(np.median, bands)
    if m.h >= 45 and m.w <= .24*m.h and (mid < .26 or mid > .74):
        tips = [y-m.top for a, b, y in m.runs if b-a >= .68*m.w]
        if (tips and min(tips) < .05*m.h and max(tips) >= .95*m.h
                and all(abs(x-mid) <= .18 for x in bands[1])):
            return "[" if mid < .26 else "]"
    if mid+.22 < min(start, stop):
        return "("
    if mid-.22 > max(start, stop):
        return ")"


def _touching_operand(mark):
    """Cut through a short bridge between a tall opening arc and a factor."""
    if mark.h < 44 or not .16*mark.h <= mark.w <= .48*mark.h:
        return
    start, stop = round(.24*mark.h), round(.76*mark.h)
    mask = np.zeros((mark.h, mark.w), dtype=bool)
    for a, b, y in mark.runs:
        mask[y-mark.top, a-mark.left:b-mark.left] = True
    middle = mask[start:stop]
    counts = middle.sum(axis=0)
    lo, hi = round(.23*mark.w), round(.66*mark.w)
    split = lo + int(counts[lo:hi].argmin())
    if (counts[split] > .07*mark.h or counts[:split].max() < .39*mark.h
            or counts[split:].max() < .18*mark.h):
        return
    rows, cols = np.nonzero(middle[:, split:])
    if rows.min() == 0 or rows.max()+1 == len(middle):
        return
    mask[start:stop, split:] = False
    arc = _display.components(mask)
    if len(arc) != 1 or _delimiter(arc[0]) != "(":
        return
    runs = [(max(a, mark.left+split), b, y) for a, b, y in mark.runs
            if start <= y-mark.top < stop and b > mark.left+split]
    return _display.Mark(mark.left+split+int(cols.min()), mark.top+start+int(rows.min()),
                         mark.left+split+int(cols.max())+1, mark.top+start+int(rows.max())+1, runs)


def _stop(mark):
    """Look for a thinning leftward tail on the last row of a comma."""
    m = mark
    head = [a+b for a, b, y in m.runs if y <= m.top+.50*m.h]
    tail = [(a, b) for a, b, y in m.runs if y >= m.top+.55*m.h]
    if m.h > m.w and head and any(
            b-a < .66*m.w and a+b <= np.median(head)-round(.46*m.w) for a, b in tail):
        return ","
    if m.h <= 1.5*m.w or (m.h < 2*m.w and tail and all(b-a >= .64*m.w for a, b in tail)):
        return "."
    return ","


def _limit_zero(ink, reader):
    """Recheck a lone bracket in a bound for the closed loop of a zero."""
    h, w = ink.shape
    if not (12 <= h <= 36 and .37*h <= w <= .85*h):
        return
    # Descending ink on a worn zero may give it a bracket's proportions.
    # A true parenthesis has no tall strip enclosed on all four sides.
    dark = ink > 105
    enclosed = ~dark
    for axis in (0, 1):
        enclosed &= np.maximum.accumulate(dark, axis=axis)
        enclosed &= np.flip(np.maximum.accumulate(np.flip(dark, axis), axis=axis), axis)
    if not any(b-a >= .30*h and a <= .40*h and b >= .56*h
               for a, b in _runs(enclosed.any(axis=1))):
        return
    readings = reader.model.predict([ink[:-n] for n in range(1, round(.18*h)+1)])[0]
    votes = sorted(readings[:, _print.LABELS.index("0")], reverse=True)
    if votes[1] >= .9:
        return float(votes[1])


class Parser:
    def __init__(self, gray, reader, *, book=None):
        self.gray = gray
        self.reader = reader
        self.book = book
        self.cache = {}

    def power(self, marks):
        """A short raised exponent after a tall delimiter."""
        if len(marks) == 3:
            # A slanted 1/α can be three separate islands. Check the
            # individual strokes before resizing to a single x-height.
            a, slash, b = sorted(marks, key=lambda mark: mark.left)
            if (slash.h >= 14 and slash.w <= .65*slash.h and a.bottom < b.top
                    and a.right <= slash.left+.12*slash.h and b.left >= slash.right-.12*slash.h
                    and a.top <= slash.top+.10*slash.h and b.bottom >= slash.bottom-.10*slash.h):
                parts = [self.literal([m]) for m in (a, slash, b)]
                if all(t and len(t) == 1 and t[0].score >= .9 for t in parts):
                    labels = [t[0].text for t in parts]
                    if labels[1] == "/" and _notation._index(labels):
                        return [Atom(t[0].text, t[0].box, t[0].score, "^") for t in parts]
        ink = geometry.pixels(self.gray, marks)
        if cut := _print._slashed_pair(ink, (0, 0, ink.shape[1], ink.shape[0])):
            scores, _ = self.reader.model.predict(cut)
            a, b = (_print.LABELS[row.argmax()] for row in scores)
            strength = float(scores.max(1).min())
            if strength >= .91 and a.isdigit() and b.isdigit():
                return [Atom(a+"/"+b, geometry.bounds(marks), strength, "^")]
        digits = self.literal(marks)
        if not digits or any(a.level or a.score < .85 for a in digits):
            return
        if len(digits) <= 3 and _notation._index([a.text for a in digits]):
            return [Atom(a.text, a.box, a.score, "^") for a in digits]

    def text(self, marks, *, allow_close=True, depth=0):
        if depth >= 5:
            return self.literal(marks)
        # A detached fleck before a full-sized letter at the start of
        # a relation may resemble a product dot with no left operand.
        if len(marks) >= 6:
            first, second = sorted(marks, key=lambda m: m.left)[:2]
            if (first.left <= 2 and first.h <= .11*second.h and first.w <= .18*second.h
                    and second.left-first.right >= .20*second.h and second.h >= .60*len(self.gray)
                    and len(first.runs) <= 4):
                tail = self.literal([m for m in marks if m is not first])
                if tail and _notation._letter(tail[0].text) and any(t.text == "=" for t in tail):
                    return tail
        # A large enclosing parenthesis is a poor guide to type size.
        # Separate it from the ordinary text and keep its raised power
        # with it, even when the ink extents overlap in x.
        for m in sorted(marks, key=lambda mark: (-mark.h, mark.left)):
            if m.h < 32 or not any((.14*m.h <= c.h <= .40*m.h and c.w > .1*m.h)
                                   or (len(marks) == 2 and max(c.h, c.w) < .13*m.h
                                       and .42*m.h <= c.top-m.top <= .65*m.h)
                                   for c in marks):
                continue
            attached = _touching_operand(m)
            char = "(" if attached else _delimiter(m)
            confidence = .98
            if not char and m.h >= 45 and .10*m.h <= m.w <= .25*m.h:
                # Reset the reference height beside a tall brace too.
                # The middle cusp distinguishes it from a parenthesis.
                brace = self.literal([m])
                if (brace and len(brace) == 1 and brace[0].text in (r"\{", r"\}")
                        and brace[0].score >= .9):
                    char, confidence = brace[0].text, brace[0].score
            if not char:
                continue
            if not attached and any(c is not m and .68*m.h <= c.h <= m.h and c.w > .34*m.h
                                    for c in marks):
                # Ordinary parentheses on the text line supply useful
                # information about case and the height of indices.
                continue
            group = [c for c in marks if c.left < m.left]
            after = [c for c in marks if c.left >= m.left and c is not m]
            if char in ("(", "[", r"\{"):
                if attached:
                    after.insert(0, attached)
                # Large delimiters can occur on both sides of an
                # operator. Re-estimate type height on the remaining
                # span so the other bracket cannot displace its indices.
                prefix = self.text(group, allow_close=allow_close, depth=depth+1) if group else []
                suffix = self.literal(after) if after else []
                if prefix is not None and suffix is not None and (not attached or suffix[0].score >= .96):
                    return prefix+[Atom(char, geometry.bounds([m]), confidence)]+suffix
            elif allow_close:
                raised = [c for c in after if c.left < m.right+.38*m.h and c.bottom < m.top+.35*m.h]
                power = self.power(raised) if raised else []
                if power is None:
                    continue
                prefix = self.literal(group) if group else []
                rest = [c for c in after if c not in raised]
                suffix = self.text(rest, allow_close=False, depth=depth+1) if rest else []
                if (len(rest) == 1 and max(rest[0].w, rest[0].h) < .13*m.h
                        and .42*m.h <= rest[0].top-m.top <= .65*m.h):
                    stop = rest[0]
                    suffix = [Atom(_stop(stop), geometry.bounds(rest), .93)]
                if prefix is not None and suffix is not None:
                    return prefix+[Atom(char, geometry.bounds([m]), confidence)]+power+suffix
        return self.literal(marks)

    def literal(self, marks, *, limit=False):
        if not marks:
            return
        if len(marks) >= 5:
            # A clipped tip from another line may sit directly above a
            # digit, turning it into punctuation. Compare the gap to the
            # height of the type in this field, not the whole display.
            h = max(m.h for m in marks)
            main = [m for m in marks if m.h >= .55*h]
            if h >= 16 and len(main) >= 3:
                _, t, _, b = geometry.bounds(main)
                marks = [m for m in marks if not (
                    t-m.bottom > .85*h and max(m.w, m.h) <= .40*h or
                    m.top-b > .50*h and m.h <= .10*h and 3*m.h <= m.w <= .42*h)]
        if len(marks) == 2:
            body, speck = sorted(marks, key=lambda mark: -mark.h)
            # An isolated flyspeck high beside a single full-size letter
            # can look like a second, highly confident italic character.
            if (body.h >= 18 and max(speck.w, speck.h) <= .10*body.h
                    and speck.left-body.right > .65*body.h
                    and body.top < speck.top < body.top+.35*body.h):
                marks = [body]
        left, top, r, b = geometry.bounds(marks)
        ink = geometry.pixels(self.gray, marks)
        key = left, top, r, b, limit, ink.tobytes()
        if key not in self.cache:
            self.cache[key] = _literal(ink, left, top, self.reader, limit=limit, book=self.book)
        return self.cache[key]

    def row(self, parts, depth=0, *, figures=None):
        if depth > 5:
            return
        if figures is None:
            figures = []
        atoms = []
        units = []
        for kind, box, args in parts:
            if kind == "text":
                line = self.text(args[0])
                if not line:
                    return
                atoms.extend(line)
                figures.extend(c for c in line if c.text == "1" and c.score >= .95)
                continue
            command = "\\" + kind
            scores = []
            fields = []
            if kind == "sqrt" and len(args) == 2:
                degree = self.literal(args[1])
                if (not degree or len(degree) != 1 or degree[0].score < .90
                        or not (degree[0].text.isdigit() or _notation._letter(degree[0].text))):
                    return
                command += "["+degree[0].text+"]"
                scores.append(degree[0].score)
                args = args[:1]
            for j, part in enumerate(args):
                if not part:
                    continue
                if kind == "lim" and j == 1:
                    letters = self.literal(part, limit=True)
                    if not letters:
                        return
                    scores.extend(t.score for t in letters)
                    continue
                inner = self.row(geometry.split(part), depth+1, figures=figures)
                if not inner:
                    return
                # One-sided limits at an endpoint can end in a sign.
                value = _compose(inner)
                if (not value and kind in ("int", "sum") and len(part) == len(inner) == 1
                        and inner[0].text in ("(", ")")):
                    score = _limit_zero(geometry.pixels(self.gray, part), self.reader)
                    if score:
                        value = "0"
                        inner = [Atom(value, inner[0].box, score)]
                if (not value and kind == "sum" and j == 1 and len(inner) == 1
                        and inner[0].text == r"\ast" and inner[0].score >= .9):
                    value = r"\ast"
                if (not value and kind == "int" and len(inner) == 2 and inner[0].text.isdigit()
                        and inner[1].text in ("+", "-") and not any(a.level for a in inner)):
                    value = inner[0].text+inner[1].text
                if not value:
                    return
                # The flag on a small numerator may look like a serif
                # on I or l. Confirm a weak 1 against two distinct,
                # high-confidence digits elsewhere in this expression.
                if (kind == "frac" and j == 0 and value == "1" and len(inner) == 1
                        and .40 <= inner[0].score < .90 and len(figures) >= 2
                        and _unit_power(self.gray, inner[0].box, figures, required=2)):
                    inner = [Atom(value, inner[0].box, .90)]
                if kind in ("sum", "int", "lim"):
                    units.extend(c for c in inner if c.text == "1")
                fields.append(value)
                scores.extend(t.score for t in inner)
                if kind == "lim" and not any(op in value for op in (r"\to", r"\rightarrow")):
                    return
                if kind in ("lim", "int", "sum"):
                    command += "_^"[j]
                command += "{"+value+"}"
            if kind in ("int", "sum"):
                command += " "
            # At script size the flag of a 1 can become a symmetric
            # serif. Only change a raised ratio with a numeric denominator
            # and a matching full digit in a limit on this very row.
            if (kind == "frac" and len(fields) == len(scores) == 2 and fields[0] in ("I", "l")
                    and scores[0] < .97 and fields[1].isdigit() and scores[1] >= .95
                    and atoms and _notation._letter(atoms[-1].text) and box[3] < atoms[-1].box[1]
                    and _unit_power(self.gray, geometry.bounds(args[0]), units)):
                command = r"\frac{1}{" + fields[1] + "}"
                scores[0] = .86
            if (kind == "frac" and len(fields) == len(scores) == 2 and fields[0] in _notation.GREEK
                    and fields[0] != fields[1] and fields[0].lower() == fields[1].lower()
                    and max(scores) >= .98 and min(scores) >= .55):
                # The same symbol in upper and lower case (e.g. Λ/λ)
                # supports a worn letter on one side of the rule. Keep
                # both original votes and require comparable type size.
                a, b = map(geometry.bounds, args)
                if .86 <= (a[3]-a[1])/(b[3]-b[1]) <= 1.16:
                    scores = [max(.80, score) for score in scores]
            atoms.append(Atom(command, box, min(scores)))
        return atoms

    def wrapped(self, rows):
        """Typeset continuations can repeat the equals sign on both lines."""
        first, second = [self.row(geometry.split(row)) for row in rows]
        if not first or not second or len(first) < 3 or len(second) < 2:
            return
        if (any(a.text != "=" or a.score < .95 or a.level for a in (first[-1], second[0]))
                or not any(a.text.startswith((r"\frac{", r"\sqrt")) for a in first+second)
                or not any(a.text in _notation._RELATIONS and not a.level for a in first[:-1])):
            return
        left, right = _compose(first[:-1]), _compose(second[1:])
        if left and right and left[-1] not in ".,;:":
            return left+"="+right, [a.score for a in first+second]

    def recognize(self, *, allow_continuation=False):
        readings = {}
        for cutoff in (172, 115, 205, 78, 225):
            # Try faded strokes once, on an otherwise unreadable
            # display. A pale background must not become foreground.
            if cutoff == 225 and (readings or not allow_continuation
                                  or not np.any((self.gray >= 205) & (self.gray < 225))
                                  or np.count_nonzero(self.gray < 225) > .40*self.gray.size):
                break
            marks = _display.components(self.gray < cutoff)
            if not marks or len(marks) > 160:
                continue
            fixed = geometry.reconnect(self.gray, marks, continuation=allow_continuation)
            parser = self
            if fixed is not None:
                marks = _display.components(fixed < cutoff)
                parser = Parser(fixed, self.reader, book=self.book)
                parser.cache = self.cache
            marks = geometry.trim_edge(marks, len(self.gray))
            marks = geometry.prepare(marks)
            if allow_continuation and (rows := geometry.wrapped(marks)):
                pair = parser.wrapped(rows)
                if pair:
                    text, scores = pair
                    readings.setdefault(text, []).append(.4*sum(scores)/len(scores)+.6*min(scores))
                continue
            parts = list(geometry.split(marks))
            if not any(kind != "text" for kind, _, _ in parts):
                continue
            atoms = parser.row(parts)
            if not atoms or not any(a.text.startswith((r"\frac{", r"\sqrt", r"\sum_", r"\sum^",
                                                        r"\lim_", r"\int_", r"\int^"))
                                    for a in atoms):
                continue
            text = _compose(atoms)
            if not text and allow_continuation:
                text = _continuation(atoms) or _numbered(atoms)
            if not text:
                continue
            scores = [a.score for a in atoms]
            strength = .4*sum(scores)/len(scores)+.6*min(scores)
            readings.setdefault(text, []).append(strength)
        if readings:
            # In a near tie, keep punctuation visible in the darker views.
            def quality(s):
                value = max(readings[s])+.04*len(readings[s])
                if s[-1] in ".,;" and s[:-1] in readings:
                    value += .01
                # Check the same arithmetic expression in different
                # fields before deciding between a 1 and a lower-case l.
                for term in re.finditer(r"(?<![a-zA-Z\\])[a-z][+-]1(?!\d)", s):
                    if (s.count(term[0]) > 1 and s[:term.end()-1]+"l"+s[term.end():] in readings):
                        return value+.06
                return value

            text = max(readings, key=quality)
            scores = readings[text]
            return text, max(scores), len(scores)
