"""Positions and grammar for separated mathematical type."""
import re
import string

from . import _letters, _special

OTHER = "<reject>"
SIGNS = {"+", "-", "=", "<", ">", "/", r"\to", r"\simeq", r"\circ", r"\leftarrow", r"\hookrightarrow",
         r"\hookleftarrow", r"\Leftarrow", r"\Leftrightarrow", r"\ll", r"\gg", r"\cdot"}
SIGNS.update("\\" + x for x in (*_special.BINARY.values(), *_special.RELATION.values()))
OPEN = {"(": ")", "[": "]", r"\{": r"\}"}
CLOSE = set(OPEN.values())
PUNCT = {".", ",", ";", ":", "?"}
PRIMES = {"'", "''", "'''"}
_LETTERS = set(string.ascii_letters)
_SHORT_LETTERS = set("acemnorsuvwxz")
FUNCTIONS = set(("sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth "
                 "ln lg log exp lim max min sup inf det dim ker").split())
_OPERATOR_NAMES = {"tg", "ctg", "arctg", "arcctg", "tr"}
_SHORT_NAMES = {word for word in FUNCTIONS | _OPERATOR_NAMES if len(word) == 2}
_RELATIONS = {"=", "<", ">", r"\to", r"\longrightarrow", r"\lessgtr", r"\gtrless",
              *("\\" + name for name in _special.RELATION.values())}
SIGNS.update(_RELATIONS)
ROMAN = re.compile(r"(?:Hom|Ext|Tor|Aut|End|Ker|[A-Z]{2}[a-z]{2,3})")
GREEK = {_letters.latex(c) for c in _letters.GREEK}
_DIFFERENTIALS = set("rstuvxyzS") | GREEK
_DESCENDERS = {"f", "g", "j", "p", "q", "y", r"\beta", r"\gamma", r"\mu", r"\phi", r"\varphi",
                r"\rho", r"\chi", r"\psi"}


def _letter(label):
    return label in _LETTERS or label in GREEK or label.startswith((r"\math", r"\boldsymbol{"))


def _fraction(label):
    return len(label) == 3 and label[1] == "/" and label[0].isdigit() and label[2].isdigit()


def _script(prev, box, height, descender, last=None):
    a, b, e, d = prev
    x, y, r, t = box
    h = d-b
    if x-(last if last is not None else e) > .5*height or t-y > .86*height:
        return ""
    # A disconnected mark directly above the main letter can be an
    # accent or ink from a different line. Scripts start to its right.
    if x < a+.50*(e-a) and r <= e and t <= b:
        return ""
    if (x-(last if last is not None else e) <= .39*height and t <= d-.22*h and y <= b+.25*h and t-y < 1.12*h
            and y+t < b+d-.15*h):
        return "^"
    if (y >= b+.13*h and t >= d+(-.17 if descender else (-.03 if y > b+.35*h else .06))*h
            and t-y <= 1.20*h and y+t >= b+d+(round(.13*h) if descender else .26*h)):
        return "_"
    return ""


def _raised_parentheses(labels, boxes, start, base):
    """Distinguish a parenthesized derivative order from a function call."""
    x, y, end, stop = boxes[base]
    h = stop-y
    if boxes[start][0]-boxes[start-1][2] > .36*h:
        return -1
    for j in range(start, min(len(labels), start+5)):
        _, top, _, bottom = boxes[j]
        if bottom > stop-.25*h or top > y+.25*h:
            return -1
        if labels[j] == ")":
            if (j >= start+2 and max(top, boxes[start][1]) < y-.10*h
                    and abs(bottom-boxes[start][3]) < .2*h):
                return j
            # In some fonts the raised pair starts at the top of a
            # capital. Require both brackets to be small, well above the
            # baseline and aligned, with a complete order between them.
            if (j >= start+2 and _letter(labels[base]) and labels[base] not in _DESCENDERS
                    and max(top, boxes[start][1]) <= y+.05*h
                    and max(bottom, boxes[start][3]) <= y+.72*h
                    and max(bottom-top, boxes[start][3]-boxes[start][1]) <= .79*h
                    and abs(bottom-boxes[start][3]) <= .10*h
                    and _index(labels[start:j+1])):
                return j
            # The derivative order on a tall italic f can start level
            # with its ascender. A second pair of full-size parentheses
            # supplies a scale for the small raised pair.
            if (j >= start+2 and j+1 < len(labels) and labels[j+1] == "("
                    and max(bottom, boxes[start][3]) <= y+.61*h
                    and max(bottom-top, boxes[start][3]-boxes[start][1]) <= .63*h
                    and boxes[j+1][3]-boxes[j+1][1] >= .82*h
                    and boxes[j+1][3]-bottom >= .28*h):
                return j
            break
    return -1


def _raised_factor(labels, boxes, start):
    """Verify both steps of the shift in a negative power such as e^(-t²)."""
    if (start+2 >= len(boxes) or not labels[start+2].isdigit()
            or not _letter(labels[start+1]) or labels[start+1] in _DESCENDERS
            or not _letter(labels[start-1]) or labels[start-1] in _DESCENDERS):
        return False
    _, top, end, stop = boxes[start-1]
    x, y, r, b = boxes[start]
    a, t, u, v = boxes[start+1]
    q, high, _, low = boxes[start+2]
    size = stop-top
    return (size >= 10 and max(x-end, a-r, q-u) <= .24*size and x >= end-.10*size
            and .45*size <= v-t <= .82*size and v <= stop-.22*size and t <= top+.05*size
            and abs(y+b-t-v) <= .23*size and y+b <= 2*top+.74*size
            and high <= t-.3*(v-t) and low <= t+.44*(v-t) and low-high <= 1.26*(v-t))


def _raised_ratio(labels, boxes, i, base):
    """Distinguish x^(p/q) from x^p divided by a baseline q."""
    if (i+1 >= len(labels) or labels[i] != "/" or labels[i+1] == "0"
            or not all(c.isdigit() or _letter(c) for c in (labels[i-1], labels[i+1]))):
        return False
    _, y, _, bottom = boxes[base]
    h = bottom-y
    _, top, end, stop = boxes[i-1]
    left, start, right, finish = boxes[i]
    x, t, _, b = boxes[i+1]
    # A closing delimiter extends above the x-height and below the
    # baseline. A full-size slash at its side still reaches the baseline.
    closing = labels[base] in CLOSE
    # With a short lowercase base the ascender of 1 and the descender
    # of q can differ by a third of the x-height. Check that *both*
    # ends of the denominator are raised, as well as the slash.
    if (labels[base] in _SHORT_LETTERS and max(top, t) <= y-.13*h
            and max(stop, b) <= bottom-.22*h and max(abs(stop-b), abs(t-top)) <= .36*h
            and max(left-end, x-right) <= .46*h and start <= max(top, t)
            and min(stop, b)-.13*h <= finish <= bottom-.10*h):
        return True
    return (max(stop, b) <= bottom-.27*h and max(top, t) <= y+(.22 if closing else .05)*h
            and max(abs(stop-b), abs(t-top)) <= .2*h and max(left-end, x-right) <= .30*h
            and start <= max(top, t) and min(stop, b)-.09*h <= finish <= bottom-.16*h
            and (not closing or finish-start <= .77*h))


def _short_power(labels, boxes, i):
    """Resolve a small rise using the full-size factor after a negative power."""
    if i+2 >= len(labels) or not _letter(labels[i-1]) or labels[i-1] in _DESCENDERS:
        return False
    _, y, end, stop = boxes[i-1]
    h = stop-y
    left, top, r, bottom = boxes[i]
    x, t, right, b = boxes[i+1]
    if (h < 12 or not -.09*h <= left-end <= .20*h or not -.08*h <= x-r <= .24*h
            or r-left < 3*(bottom-top) or top+bottom > y+stop
            or abs(top+bottom-t-b) > .47*h or t > y-.13*h or b > stop-.14*h):
        return False
    if _fraction(labels[i+1]):
        # A slanted fraction is taller than a script digit. Its centre
        # is high, and the next factor returns to the preceding baseline.
        a, _, _, d = boxes[i+2]
        return (_letter(labels[i+2]) and -.10*h <= a-right <= .20*h and abs(d-stop) <= .17*h
                and t <= y-.24*h and b-t <= 1.35*h)
    if (i+3 < len(labels) and labels[i-1] == "e" and _letter(labels[i+1])
            and labels[i+2] == "d" and labels[i+3] == labels[i+1]):
        # The differential provides a second impression of the same
        # variable, e.g. the two sizes of t in exp(-t) dt.
        _, line, _, base = boxes[i+3]
        return (.36*h <= boxes[i+2][0]-right <= 1.45*h and abs(base-stop) <= .26*h
                and b-t <= .87*(base-line) and base-b >= .26*h)
    return False


def _raised_call(labels, boxes, i):
    """A small function and its parentheses in the power of a bracketed base."""
    if (i+3 >= len(labels) or labels[i-1] not in CLOSE or not _letter(labels[i])
            or labels[i+1] != "(" or labels[i+3] != ")" or not _letter(labels[i+2])):
        return False
    _, y, end, stop = boxes[i-1]
    h = stop-y
    group = boxes[i:i+4]
    return (h >= 18 and 0 <= group[0][0]-end <= .28*h and group[1][1] <= y+.10*h
            and max(b for _, _, _, b in group) <= y+.66*h
            and max(b-t for _, t, _, b in group) <= .56*h
            and max(a[0]-b[2] for a, b in zip(group[1:], group)) <= .36*h)


def _index_comma(boxes, base, i):
    """Keep the separator between two lowered operands in the same index."""
    _, top, _, bottom = boxes[base]
    h = bottom-top
    a, comma, b = boxes[i-1:i+2]
    return (min(a[3], b[3]) >= bottom+.13*h and abs(a[3]-b[3]) <= .18*h
            and min(a[1], b[1]) >= top+.25*h and max(a[3]-a[1], b[3]-b[1]) <= 1.28*h
            and comma[1] >= bottom-.1*h and comma[3] >= min(a[3], b[3])
            and max(comma[0]-a[2], b[0]-comma[2]) <= .55*h)


def _raised_groups(labels, boxes, levels):
    """Keep inner powers when the sign and both parentheses are raised."""
    for i in range(1, len(labels)-3):
        if (labels[i] not in ("-", "+") or labels[i+1] != "(" or levels[i-1]
                or not _letter(labels[i-1]) or labels[i-1] in _DESCENDERS):
            continue
        _, y, end, stop = boxes[i-1]
        h = stop-y
        x, t, r, b = boxes[i]
        left, top, _, bottom = boxes[i+1]
        if (h < 10 or not -.10*h <= x-end <= .30*h or not -.10*h <= left-r <= .32*h
                or max(b, bottom) > stop-.30*h or top > y-.22*h
                or abs(t+b-top-bottom) > .32*h or levels[i+1]):
            continue
        for j in range(i+2, min(len(labels), i+16)):
            _, a, _, d = boxes[j]
            if d > stop-.23*h or len(levels[j]) > 1 or labels[j] in OPEN:
                break
            if labels[j] == ")":
                if j >= i+3 and max(abs(a-top), abs(d-bottom)) <= .16*h:
                    levels[i:j+1] = ["^"] + ["^"+level for level in levels[i+1:j+1]]
                break


def roles(labels, boxes, top, height, *, layout=None, measured=None):
    """Place a script relative to its base, including any intervening primes."""
    base = None
    raised_end = -1
    result = []
    for i, (label, box) in enumerate(zip(labels, boxes, strict=True)):
        x, y, r, b = box
        prev = result[-1] if result else ""
        if base is not None and label == "(" and i > raised_end:
            raised_end = _raised_parentheses(labels, boxes, i, base)
        if base == i-1 and i > raised_end:
            if (i+2 < len(labels) and labels[i+1] == "/" and x-boxes[base][2] <= .36*height
                    and _raised_ratio(labels, boxes, i+1, base)):
                raised_end = i+2
            elif (label == "-" and i+3 < len(labels) and labels[i+2] == "/"
                  and x-boxes[base][2] <= .36*height and boxes[i+1][0]-r <= .30*height
                  and b <= boxes[base][1]+.22*(boxes[base][3]-boxes[base][1])
                  and _raised_ratio(labels, boxes, i+2, base)):
                raised_end = i+3
            elif label == "-" and _short_power(labels, boxes, i):
                raised_end = i+1
            elif _raised_call(labels, boxes, i):
                raised_end = i+3
        if (base is not None and label == "/" and prev == "^"
                and _raised_ratio(labels, boxes, i, base)):
            raised_end = i+1
        if i <= raised_end:
            result.append("^")
            continue
        if label in PRIMES:
            if base is None or b > top+.58*height or y > top+.32*height:
                return None
            result.append("")
            continue
        if label == "|":
            base = i if base is not None else None
            result.append("")
            continue
        # A comma between two raised letters belongs to the exponent.
        if (label == "," and prev == "^" and b <= top+.67*height and i+1 < len(labels)
                and _letter(labels[i-1]) and _letter(labels[i+1])
                and boxes[i+1][3] <= top+.71*height):
            result.append("^")
            continue
        if (label == "," and prev == "_" and base is not None and i+1 < len(labels)
                and all(_letter(c) or c.isdigit() for c in (labels[i-1], labels[i+1]))
                and _index_comma(boxes, base, i)):
            result.append("_")
            continue
        if label in PUNCT or label in OPEN or label in CLOSE or label == "!":
            base = i if label in CLOSE else None
            result.append("")
            continue
        role = ""
        if base is not None:
            descender = labels[base] in _DESCENDERS
            _, by, _, bottom = boxes[base]
            size = bottom-by
            role = _script(boxes[base], box, height, descender, boxes[i-1][2])
            if (role == "^" and labels[base] in (r"\sum", r"\prod") and _letter(label)
                    and i == base+1 and x >= boxes[base][2] and b-y >= .52*size
                    and b >= by+.62*size and y >= by-.05*size):
                # The operator spans more than the cap height of the
                # summand. A baseline b in ∑ b_n can look like a limit.
                role = ""
            if (role == "_" and not descender and not labels[base].startswith(r"\mathfrak")
                    and b < boxes[base][3]+.075*height):
                role = ""
            if (role == "^" and descender and y >= by-.08*height
                    and (b-y >= .5*height or label in GREEK)):
                role = ""
            if (role == "^" and labels[base] in CLOSE and label == "d"
                    and i+1 < len(labels) and labels[i+1] in _DIFFERENTIALS
                    and abs(y-by) <= .12*size and b-y >= .72*size and b >= by+.65*size
                    and abs(boxes[i+1][3]-b) <= .12*size):
                # The ascender of dx after f(x) can reach above the
                # parenthesis. Both letters still share the baseline.
                role = ""
            if (role == "^" and (labels[base] in CLOSE or labels[base] == "|") and y >= by-.03*height
                    and b > by+(.61 if label.isdigit() else .53)*size):
                # A lowercase letter can sit just below the middle of
                # a tall delimiter. Check the baseline of the full
                # arithmetic exponent before treating it as a factor.
                raised_sum = (i+2 < len(labels) and labels[i+1] in ("+", "-")
                              and labels[i+2].isdigit() and _letter(label)
                              and max(b, boxes[i+2][3]) <= by+.63*size
                              and abs(boxes[i+2][3]-b) <= .15*size
                              and boxes[i+2][2]-x <= 2.2*size)
                # The exponent following a parenthesized power can
                # have a descender. Compare it to the inner exponent.
                raised_pair = (label in _DESCENDERS and base and result[base-1] == "^"
                               and y <= by+.18*size and b <= by+.62*size
                               and abs(boxes[base-1][1]-y) <= .1*size
                               and abs(boxes[base-1][3]-b) <= .1*size)
                if not (raised_sum or raised_pair):
                    role = ""
            if (role == "_" and prev == "_" and b < boxes[i-1][3]-.12*height
                    and not (i == base+3 and labels[i-1] in _DESCENDERS
                             and abs(b-boxes[i-2][3]) <= .10*size and b >= bottom+.14*size)):
                role = ""
            # A full-height letter or figure after a descender can share
            # the baseline even when both its top and bottom sit higher.
            if (role == "^" and descender and (label.isdigit() or label in string.ascii_uppercase
                                               or label in {"b", "d", "h", "k", "l", r"\delta", r"\theta", r"\lambda"})
                    and b-y >= .90*size and b >= by+.60*size):
                role = ""
            if role == "_" and label in _DESCENDERS and b-y >= .65*size and y < by+.5*size:
                # With tight italic kerning the tail of a full-size y
                # can drop even lower than a neighbouring subscript.
                overlap = (x < boxes[base][2] and b-y >= .94*size and i == base+1
                           and y < by+.40*size)
                # When both letters descend, a smaller second glyph
                # shifted down at *both* ends can be a real index.
                lowered = (descender and i == base+1 and y >= by+.33*size
                           and b >= bottom+.17*size and b-y <= .87*size)
                if not lowered and b <= bottom+(.48 if overlap else .4)*size:
                    role = ""
            if (role == "_" and labels[base] == "t" and label == "g"
                    and i == base+1 and y <= by+.34*size and b-y >= .95*size
                    and x-boxes[base][2] <= .20*size):
                role = ""
            # A descender or the tail of Q reaches almost to an index's
            # baseline. Check the size and position of the following ink.
            if (not role and (i == base+1 or i == base+2 and labels[i-1] in PRIMES)
                    and (descender or labels[base] == "Q")
                    and x-boxes[base][2] <= .28*size and bottom-.17*size <= b <= bottom+.2*size
                    and ((label in ("i", "j") and y >= by+.15*size and b-y <= .78*size)
                         or (labels[base] == "Q" and label.isdigit() and labels[i-1] in PRIMES
                             and y >= by+.30*size and b-y <= .68*size)
                         or (label == "i" and labels[base] in GREEK and y >= by+.11*size and b-y <= .82*size)
                         or (label in ("m", "n") and y >= by+.48*size and b-y <= .54*size))):
                role = "_"
            # A row such as A_1 = ... = A_m can put an italic m
            # almost on the cap baseline. A repeated indexed capital
            # gives an independent height reference for that small m.
            if (not role and (i == base+1 or i == base+2 and prev == "_" and labels[i-1].isdigit())
                    and label in _SHORT_LETTERS and labels[base] in string.ascii_uppercase
                    and y >= by+.45*size and b-y <= .54*size and 0 <= x-boxes[i-1][2] <= .20*size
                    and bottom-.06*size <= b <= bottom+.1*size and base and labels[base-1] in _RELATIONS
                    and any(labels[j] == labels[base] and result[j+1] == "_"
                            and abs(boxes[j][3]-bottom) <= .15*size for j in range(base-1))):
                role = "_"
            # A raised digit can be taller than a lowercase x.
            if (not role and (label.isdigit() or _fraction(label)) and i == base+1 and _letter(labels[base])
                    and x-boxes[base][2] <= .25*height and y <= by-.3*size
                    and b <= by+(.61 if _fraction(label) else .4)*size and b-y <= 1.36*size):
                role = "^"
            # A subscript figure may be taller than a lowercase base with
            # no ascender. At low resolution the drop can be just one pixel.
            if (not role and label.isdigit() and i == base+1 and _letter(labels[base])
                    and x-boxes[base][2] <= .36*size and y >= by+.06*size
                    and (b >= bottom+.055*size or (labels[base].startswith(r"\math")
                         and y >= by+.42*size and b >= bottom-.04*size))
                    and b-y <= 1.33*size):
                role = "_"
            # The dot of a lowered i can make it taller than a short
            # base with no ascender. Require a clear drop of both ends.
            if (not role and label == "i" and i == base+1 and labels[base] in _SHORT_LETTERS
                    and x-boxes[base][2] <= .30*size and y >= by+.35*size
                    and b >= bottom+.44*size and b-y <= 1.36*size):
                role = "_"
            if (not role and i in (base+1, base+2) and labels[base] in GREEK
                    and (label == "i" or prev == "_" and label.isdigit())
                    and x-boxes[i-1][2] <= .35*size and y >= by+.24*size
                    and b >= bottom+.44*size and b-y <= 1.36*size):
                role = "_"
            # A closing delimiter already extends below the baseline.
            if (labels[base] in CLOSE and label.isdigit() and i == base+1
                    and y >= by+.4*size and b >= bottom-.04*size
                    and b-y <= .7*size and x-boxes[base][2] <= .33*height):
                role = "_"
            if prev and labels[i-1] in ("+", "-", ","):
                if prev == "_" and y >= top+.35*height or prev == "^" and b <= top+.66*height:
                    role = prev
                elif prev == "^" and labels[i-1] == "-" and i == base+2 and _raised_factor(labels, boxes, i-1):
                    role = "^"
            if label in SIGNS:
                # A terminal plus or minus can mark one side of a domain.
                # Require a smaller sign on the lower baseline without a
                # following operand. A binary operation stays on the line.
                if (label in ("+", "-") and i == base+1 and _letter(labels[base])
                        and (i+1 == len(labels) or labels[i+1] in PUNCT | CLOSE)
                        and .26*size <= r-x <= .64*size and 0 <= x-boxes[base][2] <= .38*size
                        and y+b >= 2*by+1.57*size and b-y <= .57*size
                        and by+.80*size <= b <= bottom+.33*size):
                    role = "_"
                elif label == r"\ast" and (b <= top+.57*height or role == "^" and b <= by+.60*size):
                    role = "^"
                elif (label == r"\perp" and role == "^" and b <= by+.62*size
                      and (i+1 == len(labels) or labels[i+1] in PUNCT | SIGNS | CLOSE)):
                    # The orthogonal complement has no right operand.
                    role = "^"
                elif label == "-" and i == base+1 and _raised_factor(labels, boxes, i):
                    role = "^"
                elif (label == "-" and not prev and i+1 < len(labels)
                      and (_fraction(labels[i+1]) or (
                          (_letter(labels[i+1]) or labels[i+1].isdigit())
                          and _letter(labels[base]) and .36*size <= r-x <= 1.05*size
                          and b-y <= .24*size and y >= by+.82*size
                          and boxes[i+1][3] >= bottom+.15*size
                          and (boxes[i+1][3]-boxes[i+1][1] <= .82*size
                               or labels[base] in _SHORT_LETTERS and boxes[i+1][1] >= by+.43*size
                               and boxes[i+1][3]-boxes[i+1][1] <= 1.12*size)))
                      and boxes[i+1][0]-r <= (.44 if labels[base] in _SHORT_LETTERS else .30)*size
                      and x-boxes[base][2] <= .25*size
                      and abs(y+b-boxes[i+1][1]-boxes[i+1][3]) <= .31*size
                      and _script(boxes[base], boxes[i+1], height, descender, r) == "_"):
                    role = "_"
                elif (label in (r"\pm", r"\mp", r"\ast") and i+1 < len(labels)
                      and y > top+.50*height and boxes[i+1][3] < y
                      and min(r, boxes[i+1][2]) > max(x, boxes[i+1][0])):
                    role = "_"
                elif (label == "-" and not prev and b <= by+.40*size and y <= by+.3*size
                      and i+1 < len(labels) and (labels[i+1].isdigit() or _letter(labels[i+1]))
                      and boxes[i+1][3] < by+.6*size and boxes[i+1][1] <= by+.09*size
                      and (not descender or boxes[i+1][3]-boxes[i+1][1] < .8*size)):
                    # Negative powers put the minus and operand on one raised
                    # baseline. A binary minus sits near the main midline.
                    role = "^"
                elif (label in ("+", "-") and prev == "^" and i+1 < len(labels)
                      and (labels[i+1].isdigit() or _letter(labels[i+1]))
                      and max(boxes[i+1][3], boxes[i-1][3]) <= bottom-.24*size
                      and abs(boxes[i+1][3]-boxes[i-1][3]) <= .20*size
                      and y+b <= 2*by+.9*size):
                    # A tall plus may extend below both raised operands.
                    role = "^"
                elif label in ("+", "-") and prev and (
                        (prev == "_" and (y >= top+.52*height or (
                            y >= top+.45*height and abs(b-boxes[i-1][3]) < .12*height)))
                        or (prev == "^" and b <= top+.55*height
                            and (i+1 == len(boxes) or not labels[i+1].isdigit()
                                 or boxes[i+1][3] <= boxes[i-1][3]+.20*size))):
                    role = prev
                elif (label in ("+", "-") and prev == "_" and i+1 < len(labels)
                      and labels[i+1].isdigit() and boxes[i+1][3] > bottom+.06*height
                      and (boxes[i+1][1] >= top+.31*height
                           or boxes[i+1][1] >= top+.27*height and boxes[i+1][3] >= bottom+.18*height
                           and abs(boxes[i+1][3]-boxes[i-1][3]) <= .09*height
                           or i >= 3 and labels[i-2] == "," and result[i-2] == "_"
                           and boxes[i+1][1] >= by+.35*size)
                      and y >= top+.35*height
                      and abs(y+b-boxes[i+1][1]-boxes[i+1][3]) <= .20*height):
                    # The plus in n+1 may be taller than the n. Follow
                    # its centre and the neighbouring lowered digit.
                    role = "_"
                else:
                    role = ""
            if prev == "_" and label not in SIGNS and y < boxes[base][1]-.12*height and b <= boxes[base][3]-.1*height:
                role = "^"
            # A full-height ascender after a subscript returns to the
            # baseline even when the base has a deep descender.
            if (prev == "_" and role == "^" and descender and b-y >= .68*height
                    and b >= by+.52*size):
                role = ""
            if (prev == "^" and not _fraction(labels[i-1]) and _script(boxes[i-1], box, height, False) == "_"
                    and 2*x >= boxes[i-1][0]+boxes[i-1][2]
                    and b-y <= .9*(boxes[i-1][3]-boxes[i-1][1]) and label not in SIGNS
                    and labels[i-1] not in SIGNS and b < boxes[base][3]):
                role = "^_"
            # The argument after a powered operator can look like an
            # index of the exponent, especially beside a descending g.
            # Look for the gap and baseline of the function itself.
            if (role and prev == "^" and base and labels[i-1].isdigit() and _letter(label)
                    and x-boxes[i-1][2] >= .20*size and labels[base] in _LETTERS
                    and any("".join(labels[base+1-len(name):base+1]) == name
                            for name in FUNCTIONS | _OPERATOR_NAMES)):
                ref = boxes[base-1] if descender else boxes[base]
                if abs(b-ref[3]) <= .19*(ref[3]-ref[1]) and b-y >= .50*(ref[3]-ref[1]):
                    role = ""
            if role and prev == role and labels[i-1] not in SIGNS and labels[i-1] != "," and label not in SIGNS:
                inner = _script(boxes[i-1], box, height, False)
                # The dot can make an i taller than its immediate
                # parent in a nested subscript such as the i in m_i.
                prior = boxes[i-1][3]-boxes[i-1][1]
                dotted = (prev == "_" and label == "i" and labels[i-1] in _SHORT_LETTERS
                          and x-boxes[i-1][2] <= .36*prior
                          and b-y <= 1.36*prior and y >= boxes[i-1][1]+.35*prior
                          and b >= boxes[i-1][3]+.44*prior)
                if dotted or (inner == "_" and b-y <= prior+1):
                    role += "_"
                elif (role == "^" and i == base+3 and labels[i-2] == "-"
                      and _raised_factor(labels, boxes, i-2)):
                    role += "^"
            if (layout is not None and len(role) <= 1 and label not in SIGNS
                    and x-boxes[i-1][2] <= .36*size):
                fit = layout.match(labels[base], label, boxes[base], box)
                # Preserve unambiguous signs, nested scripts, and stacked
                # pairs. A book may settle a borderline baseline decision.
                if fit is not None and (not role or not fit or role == fit):
                    if not prev or prev == fit or role == fit:
                        role = fit
                        if measured is not None:
                            measured.add(i)
        if not role:
            base = None if label in SIGNS else i
        result.append(role)
    if "(" in labels and ("-" in labels or "+" in labels):
        _raised_groups(labels, boxes, result)
    return result


def _index(chars):
    if chars and _fraction(chars[-1]) and (len(chars) == 1 or chars[:-1] in (["-"], ["+"])):
        return True
    if ((len(chars) == 3 or len(chars) == 4 and chars[0] == "-")
            and chars[-2] == "/" and chars[-1] != "0"
            and all(c.isdigit() or _letter(c) for c in (chars[-3], chars[-1]))):
        return True
    if len(chars) == 3 and chars[0] == "-" and _letter(chars[1]) and re.fullmatch(r"\^\{\d\}", chars[2]):
        return True
    if 3 <= len(chars) <= 6 and "," in chars:
        pattern = "".join("a" if c in GREEK or c in _LETTERS else c for c in chars)
        return bool(re.fullmatch(r"[a0-9]{1,2},[a0-9]{1,2}(?:[-+][0-9])?", pattern))
    if len(chars) == 3 and all(len(c) == 1 and c in "ijklmnpqr" for c in chars):
        return True
    if len(chars) == 2 and all(c in _LETTERS or c in GREEK or c.isdigit() for c in chars):
        return True
    if 2 <= len(chars) <= 6:
        # Match short arithmetic indices and derivative orders. Preserve
        # each Greek command as a single atom and require both operands.
        pattern = "".join("a" if c in GREEK or c in _LETTERS else c for c in chars)
        if re.fullmatch(r"-[a0-9]{1,2}|[a0-9]{1,2}(?:[+-][a0-9]){1,2}|a?\([a0-9](?:[+-][a0-9])?\)", pattern):
            return True
    text = _special._join(chars)
    return bool(re.fullmatch(r"(?:[a-zA-Z0-9]{1,2}|[0-9]{3}|"
                             r"\\[a-zA-Z]+|\\ast\\ast|[a-zA-Z]_\{[0-9a-zA-Z]\})", text))


def _function(labels, levels, start, boxes=None, height=None, *, field=False):
    """Recognize a function name only with a visible argument or a limit."""
    if labels[start] not in _LETTERS:
        return None
    end = start
    while end < len(labels) and not levels[end] and labels[end] in _LETTERS:
        end += 1
    name = "".join(labels[start:end])
    if end < len(labels) and (levels[end] or labels[end] in OPEN):
        if name in FUNCTIONS:
            return "\\" + name, end-1
        if name in _OPERATOR_NAMES:
            return r"\operatorname{" + name + "}", end-1
        if ROMAN.fullmatch(name):
            return r"\mathrm{" + name + "}", end-1
    # A typeset function can also be followed by a single factor without
    # parentheses. Require a math context, or a gap larger than the gaps
    # inside the name. Never peel a prefix off an ordinary word.
    differential = field and end-start >= 5 and labels[end-2] == "d" and labels[end-1] in _DIFFERENTIALS
    stops = [end, end-1]
    if differential:
        stops.append(end-3)
    if boxes and end-start >= 6:
        # A product of two functions with individually spaced arguments
        # can form one uninterrupted letter run such as sin x cos x.
        for stop in range(start+2, end-3):
            if ("".join(labels[stop+1:end-1]) in FUNCTIONS
                    and min(boxes[j][0]-boxes[j-1][2] for j in (stop, stop+1, end-1)) >= .18*height):
                stops.append(stop)
    if end-start >= 4 and boxes and (field or any(c in _RELATIONS for c in labels)):
        # Two juxtaposed factors, as in cos nx or sin nt sin mt dt.
        # A second operator or differential can follow a distinct gap.
        for stop in range(start+2, min(start+7, end-1)):
            if stop+2 == end or field and boxes[stop+2][0]-boxes[stop+1][2] >= .15*height:
                stops.append(stop)
    for stop in stops:
        if stop < end and (name in FUNCTIONS or name in _OPERATOR_NAMES):
            continue
        prefix = "".join(labels[start:stop])
        if (stop-start < 2 or stop >= len(labels) or levels[stop]
                or prefix not in FUNCTIONS and prefix not in _OPERATOR_NAMES):
            continue
        arg = labels[stop]
        if not (_letter(arg) or arg.isdigit() or arg.startswith((r"\frac{", r"\sqrt{"))):
            continue
        spaced = False
        if boxes:
            gap = boxes[stop][0]-boxes[stop-1][2]
            inner = max(boxes[j][0]-boxes[j-1][2] for j in range(start+1, stop))
            spaced = gap >= .15*height and gap > inner+1
            if end-stop >= 2 and not (differential and stop == end-3):
                if not spaced or gap <= boxes[stop+1][0]-boxes[stop][2]+1:
                    continue
        if not (spaced or arg in GREEK or arg.isdigit() or field and arg.startswith((r"\frac{", r"\sqrt{"))
                or any(levels)
                or any(c in _RELATIONS or c in OPEN for c in labels)):
            continue
        if prefix in _OPERATOR_NAMES:
            return r"\operatorname{" + prefix + "}", stop-1
        return "\\" + prefix, stop-1
    if name == "id" and start and labels[start-1] == "=":
        return name, end-1
    return None


def _evaluation(labels, levels, boxes, i, height):
    """Distinguish a lowered condition on a tall bar from a second equality."""
    if (i == 0 or i+3 >= len(labels) or labels.count("|") != 1
            or not _letter(labels[i+1]) or labels[i+2] != "="
            or not (_letter(labels[i+3]) or labels[i+3].isdigit())):
        return None
    x, y, r, b = boxes[i]
    h = b-y
    if h < .78*height or r-x > .20*h or x-boxes[i-1][2] > .45*h:
        return None
    var, sign, arg = boxes[i+1:i+4]
    center = (sign[1]+sign[3])/2
    if not (.59*h <= center-y <= .87*h and .23*h <= sign[2]-sign[0] <= .60*h):
        return None
    for box in (var, arg):
        if (box[1] < y+.38*h or not .22*h <= box[3]-box[1] <= .55*h
                or abs(box[1]+box[3]-2*center) > .20*h):
            return None
    last = i+3
    value = labels[last]
    if last+1 < len(labels) and levels[last+1] == "_" and labels[last+1].isdigit():
        last += 1
        value += "_{" + labels[last] + "}"
    if any(not -.1*h <= boxes[j][0]-boxes[j-1][2] <= .25*h for j in range(i+1, last+1)):
        return None
    if last+1 < len(labels) and labels[last+1] not in PUNCT:
        if labels[last+1] != "=" or boxes[last+1][2]-boxes[last+1][0] <= 1.24*(sign[2]-sign[0]):
            return None
    return "|_{" + labels[i+1] + "=" + value + "}", last


def _cross_terms(labels, levels):
    """Keep repeated factors in products such as ax² + bxy + cy² or 2RHk + R²k."""
    terms = set()
    # A scalar followed by two explicit signed products supplies a
    # second math cue even without an equality, as in M + ia + jb.
    for i in range(len(labels)-6):
        if (labels[i] in string.ascii_uppercase and labels[i+1] in ("+", "-")
                and labels[i+4] in ("+", "-") and not any(levels[i:i+7])
                and all(labels[i+j] in _LETTERS for j in (2, 3, 5, 6))
                and (i+7 == len(labels) or labels[i+7] in PUNCT | SIGNS | CLOSE)):
            terms.update((i+3, i+6))
    if "^" not in levels:
        return terms
    powered = {labels[i-1] for i in range(1, len(labels))
               if levels[i] == "^" and labels[i].isdigit() and not levels[i-1]}
    for i in range(1, len(labels)-3):
        if (labels[i-1].isdigit() and not any(levels[i-1:i+3])
                and all(c in _LETTERS for c in labels[i:i+3])):
            factors = set(labels[i:i+3])
            elsewhere = {c for j, c in enumerate(labels) if not levels[j] and not i <= j < i+3}
            if any(c.isupper() for c in factors) and factors & powered and len(factors & elsewhere) >= 2:
                terms.update((i+1, i+2))
        if (labels[i-1] in "+-=" and labels[i+3] in "+-="
                and not any(levels[i-1:i+4]) and labels[i+1] != labels[i+2]
                and all(c in string.ascii_lowercase for c in labels[i:i+3])
                and labels[i+1] in powered and labels[i+2] in powered):
            terms.update((i+1, i+2))
    return terms


def _factor(labels, levels, boxes, i):
    """A full-sized coefficient between baseline factors, e.g. n 2π."""
    if (i+1 >= len(labels) or labels[i-1] not in _SHORT_LETTERS
            or labels[i+1] not in GREEK or any(levels[i-1:i+2])):
        return False
    a, n, b = boxes[i-1:i+2]
    h = n[3]-n[1]
    return (max(abs(a[3]-n[3]), abs(b[3]-n[3])) <= .12*h
            and max(a[2]-n[0], n[2]-b[0]) <= .10*h
            and all(.48*h <= c[3]-c[1] <= .86*h for c in (a, b)))


def _differential(atoms, levels, boxes, height):
    """Recognize dx alone, or as the separated end of a product."""
    end = len(atoms)
    if end == 2 and atoms[0] in (r"\Delta", r"\partial", r"\nabla"):
        return _letter(atoms[1])
    if (end < 2 or atoms[-2] != "d" or atoms[-1] not in _DIFFERENTIALS
            or any(levels[end-2:end])):
        return False
    if end == 2:
        return True
    # Require another math cue or a repeated variable in x dx.
    return (boxes[end-2][0]-boxes[end-3][2] >= .14*height
            and (any(levels) or end == 3 and atoms[0] == atoms[-1]
                 or any(c in _RELATIONS for c in atoms)))


def _one_sided(labels, levels, boxes, height):
    """A cropped limit condition t → a+ can end in a closely set sign."""
    if (len(labels) != 4 or labels[1] not in (r"\to", r"\rightarrow")
            or labels[-1] not in ("+", "-") or any(levels) or not _letter(labels[0])
            or not (_letter(labels[2]) or labels[2].isdigit())):
        return False
    x, y, r, b = boxes[-1]
    return (-.05*height <= x-boxes[-2][2] <= .20*height and .44*height <= r-x <= 1.35*height
            and abs(y+b-boxes[1][1]-boxes[1][3]) <= .32*height
            and (b-y >= .52*height if labels[-1] == "+" else b-y <= .28*height))


def _integral(labels, boxes):
    """Measure an integrand on its own baseline, apart from the tall sign."""
    x, y, right, bottom = boxes[0]
    height = bottom-y
    if height <= 0 or not .15*height <= right-x <= .85*height:
        return None
    end = len(labels) - int(labels[-1] in PUNCT)
    if end < 2 or boxes[1][0]-right > .55*height:
        return None
    parts = [labels[0]]
    limits = set()
    start = 1
    while start < end and start <= 2:
        char = labels[start]
        left, t, _, b = boxes[start]
        if (left-right > .30*height or b-t > .55*height
                or not (_letter(char) or char.isdigit() or char == r"\infty")):
            break
        role = "_" if t >= y+.55*height else "^" if b <= y+.44*height else ""
        if not role:
            break
        if role in limits:
            return None
        limits.add(role)
        parts.append(role + "{" + char + "}")
        start += 1
    if start < end:
        # A terminal differential is a separate factor even when the
        # compositor left no extra space between x and dx.
        stop = end
        if end-start >= 2 and labels[end-2] == "d" and labels[end-1] in _DIFFERENTIALS:
            stop -= 2
        if stop > start:
            body = boxes[start:stop]
            top = min(box[1] for box in body)
            size = max(box[3] for box in body)-top
            if not .17*height <= size <= 1.25*height or top >= y+.55*height:
                return None
            tokens = labels[start:stop]
            text = compose(tokens, roles(tokens, body, top, size), body, top, size, field=True)
            if not text:
                return None
            parts.append(text)
        parts.extend(labels[stop:end])
    return _special._join(parts + labels[end:])


def compose(labels, levels, boxes, top, height, *, field=False):
    """Return LaTeX only when every glyph is accounted for in a complete span."""
    if not labels or levels is None or OTHER in labels or "?" in labels[:-1]:
        return None
    if labels[0] == r"\int":
        return _integral(labels, boxes)
    # Require visible separation between script and text baselines. A
    # capital followed by ordinary lowercase text is not an index.
    atoms = labels[:-1] if labels[-1] in PUNCT else labels
    if len(atoms) == 1 and len(labels) == 2 and (_letter(atoms[0]) or atoms[0] == r"\infty"):
        # A low stop after a variable is not an index. Do not silently drop
        # a detached mark or infer an operand from a bare operator.
        x, y, end, stop = boxes[1]
        short = labels[1] in ".,;" and y >= top+.44*height and stop-y <= .52*height
        # A semicolon can be as tall as the x-height. Its tail reaches
        # below the letter; its top dot is above the punctuation band.
        tall = (labels[1] == ";" and x >= boxes[0][2] and stop >= boxes[0][3]+.10*height
                and end-x <= .26*height and stop-y >= .56*height)
        colon = (labels[1] == ":" and atoms[0] in string.ascii_uppercase and
                 .48*height <= stop-y <= .77*height and abs(stop-boxes[0][3]) <= .10*height)
        if (short or tall or colon) and end-x <= .36*height and boxes[0][3]-boxes[0][1] >= .70*height:
            return _special._join(labels)
        return None
    greek = len(atoms) >= 2 and all(c in GREEK for c in atoms)
    differential = _differential(atoms, levels, boxes, height)
    if _one_sided(labels, levels, boxes, height):
        return _special._join(labels)
    transpose = (4 <= len(atoms) <= 5 and atoms[-1] in {"t", "T"}
                 and levels[len(atoms)-1] == "^" and all(c in string.ascii_uppercase for c in atoms[:-1]))
    sequence = len(atoms) >= 3 and len(atoms) % 2 == 1 and all(
        c == "," if i % 2 else _letter(c) for i, c in enumerate(atoms))
    coefficient = (2 <= len(atoms) <= 3 and atoms[0].isdigit() and _letter(atoms[1])
                   and (len(atoms) == 2 or atoms[1].isupper() and atoms[2].isupper()
                        or atoms[1] in GREEK and _letter(atoms[2])))
    if coefficient and atoms[0] == "0" and boxes[0][3]-boxes[0][1] < .80*height:
        # A lowercase o next to an ascender can be an exact visual
        # match for zero. It supplies no evidence for a coefficient.
        coefficient = False
    if (not (field or greek or coefficient or differential or transpose) and "|" not in labels
            and not any(c in SIGNS or c in OPEN or c in PRIMES or c in ",;:!" for c in labels)
            and labels.count(".") < 3):
        if (len(labels) > 4 and levels.count("") > 2 and levels.count("_")+levels.count("^") < 2
                and not any(_function(labels, levels, j, boxes, height) for j in range(len(labels)-1))):
            return None
        start = 1 if len(labels) >= 2 and labels[0].isdigit() else 0
        if not any(levels) and not _function(labels, levels, start, boxes, height):
            return None
    # A tall ascender followed by lowercase text can look like a base
    # and index. In ordinary type their bottoms share the same baseline.
    if (len(atoms) >= 5 and labels[0] == "f" and labels[1] in ("o", "O", "0") and labels[2] == "r"
            and _letter(labels[3])
            and labels[4] in _RELATIONS and boxes[3][0]-boxes[2][2] > .32*height
            and all(abs(b-boxes[0][3]) <= .08*height for _, _, _, b in boxes[1:4])):
        # A detached "for" before an index range belongs to the text.
        return None
    if (len(atoms) in (2, 3) and levels[:len(atoms)] == [""] + ["_"]*(len(atoms)-1)
            and all(c in _LETTERS or c.isdigit() for c in atoms)
            and not (len(atoms) == 2 and atoms[0] in _DESCENDERS
                     and atoms[1] in ("i", "j", "k", "m", "n") and boxes[1][1] > top+.16*height)
            and any(c in _LETTERS for c in atoms[1:])
            and all(abs(box[3]-boxes[0][3]) <= .06*height for box in boxes[1:len(atoms)])):
        return None
    pieces, stack = [], []
    operand = False
    structured = field or greek or sequence or coefficient or differential
    cross_terms = _cross_terms(labels, levels)
    letters = i = 0
    argument = -1
    scripts = set()
    while i < len(labels):
        c = labels[i]
        level = levels[i]
        if level:
            if not operand or level in scripts or len(level) > 1:
                return None
            scripts.add(level)
            first = i
            chars = [c]
            i += 1
            while i < len(labels) and levels[i].startswith(level):
                char = labels[i]
                chars.append(char if levels[i] == level else levels[i][-1] + "{" + char + "}")
                i += 1
            if (level == "^" and c in ("+", "-") and len(chars) >= 4
                    and chars[1] == "(" and chars[-1] == ")"):
                # Check the whole exponent against its own baseline,
                # including balanced delimiters and the inner scripts.
                group = boxes[first:i]
                start = min(b[1] for b in group)
                size = max(b[3] for b in group)-start
                content = compose(labels[first:i], [s[1:] for s in levels[first:i]], group,
                                  start, size, field=True)
                if not content:
                    return None
                pieces.append("^{" + content + "}")
                letters = 0
                structured = True
                continue
            if level == "_" and chars in (list("min"), list("max")):
                # Named extrema use three upright letters set together
                # below the base. Keep ordinary three-letter words out.
                chars = ["\\" + "".join(chars)]
            sign = level == "_" and len(chars) == 1 and c in ("+", "-")
            if not sign and not _index(chars) and not (field and any(c.startswith(r"\frac{") for c in chars)
                                          and all(c.startswith(r"\frac{") or c.isdigit() or c in ("+", "-")
                                                  for c in chars)):
                return None
            pieces.append(level + "{" + _special._join(chars) + "}")
            letters = 0
            structured = True
            continue
        if c not in PRIMES:
            scripts.clear()
        # A baseline digit after a variable often indicates a flattened
        # index. A recognized function can take a numeric argument,
        # including a coefficient as in sin 2x.
        if (c.isdigit() and i and i != argument and (levels[i-1] or _letter(labels[i-1]))
                and not (field and _factor(labels, levels, boxes, i))):
            return None
        if c not in _LETTERS:
            letters = 0
        if c == "|" and operand and (condition := _evaluation(labels, levels, boxes, i, height)):
            c, i = condition
            structured = True
        elif c == "|":
            if labels[i:i+2] == ["|", "|"]:
                c = r"\|"
                i += 1
            if stack and stack[-1] == c:
                if not operand:
                    return None
                stack.pop()
            else:
                stack.append(c)
                operand = False
            structured = True
        elif c in OPEN:
            if (i+1 < len(labels) and boxes[i+1][1] > boxes[i][3]
                    and boxes[i+1][0] < boxes[i][2]):
                # In I_k^(1) the k is underneath the opening bracket.
                # Do not accept a left-to-right reading as I(k^1).
                return None
            stack.append(OPEN[c])
            operand = False
            structured = True
        elif c in CLOSE:
            if not operand or not stack or stack.pop() != c:
                return None
            operand = True
        elif (c == r"\hookleftarrow" and operand and labels[i-1] in CLOSE
              and ":" in labels[:i] and i == len(atoms)-1):
            # A trailing hooked arrow after the domain can denote a
            # self-map. Ordinary binary operators still require a right side.
            structured = True
        elif c in SIGNS:
            if c == "+":
                # Joined letters can be classified as a cross after
                # resizing. Check the original aspect ratio.
                x, y, end, stop = boxes[i]
                if end-x > 1.9*(stop-y):
                    return None
            # A signed entry in a tuple needs an actual sign at the
            # height of the operand. A line above may leave a speck.
            entry = False
            if (stack and i and labels[i-1] == "," and i+1 < len(labels)
                    and (labels[i+1].isdigit() or _letter(labels[i+1]))):
                x, y, end, stop = boxes[i]
                _, t, _, b = boxes[i+1]
                entry = end-x >= .35*(b-t) and abs(y+stop-t-b) <= .51*(b-t)
            unary = (c in ("+", "-", r"\pm", r"\mp")
                     and (i == 0 or labels[i-1] in _RELATIONS or labels[i-1] in OPEN or entry
                          or not operand and labels[i-1] == "|" and stack))
            if not operand and not unary and not (i == 0 and c in (r"\geq", r"\leq", "<", ">")):
                return None
            operand = False
            structured = True
        elif c in PRIMES or c == "!":
            if (not operand or c == "!" and labels[max(0, i-2):i] == ["!", "!"]
                    or c in PRIMES and "''''" in "".join(labels[max(0, i-3):i+1])):
                return None
            structured = True
        elif c == "." and labels[i:i+3] == [".", ",", "."] and (
                i > 0 and labels[i-1] == "," and labels[i+3:i+4] == [","]
                and max(box[3] for box in boxes[i-1:i+4])-min(box[1] for box in boxes[i-1:i+4]) <= .4*height):
            # Some old lists alternate dots and commas between the
            # explicit terms. Require the complete five-mark sequence.
            c = r"\ldots"
            operand = structured = True
            i += 2
        elif c == "." and labels[i:i+3] == ["."]*3:
            center = sum(a[1]+a[3] for a in boxes[i:i+3])/6
            # A comma on either side locates the baseline even in a
            # list whose final subscript has a deep descender.
            low = any(0 <= j < len(labels) and labels[j] == "," and center >= boxes[j][1]
                      for j in (i-1, i+3))
            c = r"\cdots" if center < top+.56*height and not low else r"\ldots"
            operand = structured = True
            # Some decimal expansions use a longer run of evenly
            # spaced baseline dots before the separating comma. Keep
            # a sentence-final period distinct from the ellipsis.
            if (c == r"\ldots" and i and labels[i-1].isdigit() and labels[i+3:i+5] == [".", ","]):
                dots = boxes[i:i+4]
                gaps = [b[0]-a[0] for a, b in zip(dots, dots[1:])]
                if (min(gaps) > 0 and max(gaps) <= 1.25*min(gaps)
                        and all(abs(t+b-2*center) < .10*height for _, t, _, b in dots)):
                    i += 1
            i += 2
        elif c in PUNCT:
            if c == ":" and i == len(labels)-1 and labels[i-1] not in CLOSE and not any(levels):
                return None
            # Avoid reading the two halves of a broken script as a
            # comma and a letter sitting together below the baseline.
            if (c == "," and i+1 < len(labels) and _letter(labels[i+1])
                    and boxes[i+1][1] >= top+.59*height and boxes[i][1] <= boxes[i+1][1]+.08*height):
                return None
            if not operand or (c == "." and i < len(labels)-1):
                return None
            if i < len(labels)-1:
                operand = False
        elif (name := _function(labels, levels, i, boxes, height, field=field)):
            c, i = name
            argument = i+1
            letters = 0
            operand = structured = True
        else:
            if c in _LETTERS and i not in cross_terms:
                # The differential after a scalar factor belongs to its
                # own pair, as in cos u du.
                if ((field or differential and i == len(atoms)-2)
                        and c == "d" and i+1 < len(labels) and not levels[i+1]
                        and labels[i+1] in _DIFFERENTIALS
                        and i and boxes[i][0]-boxes[i-1][2] >= .14*height):
                    letters = 0
                letters += 1
                # Products of capital matrices often end in a transpose.
                if letters > 2 and not (letters <= 4 and all(token.isupper() for token in labels[i+1-letters:i+1])
                                        and i+1 < len(labels) and levels[i+1]):
                    return None
                if letters == 2:
                    # Adjacent lowercase factors are also common words.
                    # Require an equation and an independent math cue.
                    # A compact binomial may start with a coefficient
                    # adjoining its variable. Keep plain letter pairs out.
                    binomial = (i == 1 and len(atoms) == 4 and atoms[1] in "tuvwxyz"
                                and atoms[2] in ("+", "-") and (_letter(atoms[3]) or atoms[3].isdigit())
                                and not any(levels))
                    product = (field or binomial or i-1 == argument or "=" in labels and ("(" in labels or any(levels)
                               or i+1 < len(labels) and labels[i+1] in PRIMES)
                               or r"\|" in stack and labels.count("|") >= 4
                               and any(s in _RELATIONS for s in labels)
                               or i+1 < len(labels) and levels[i+1] and (
                                   "|" in labels or labels[i+1].isdigit() or levels.count(levels[i+1]) >= 2
                                   or c.isupper() and labels[i+1] in GREEK
                                   or labels[i] == "e" and levels[i+1] == "^")
                               or c.isupper() and i+1 < len(labels) and labels[i+1] in OPEN and any(levels))
                    if (labels[i-1].islower() and labels[i-1] != "d" and not product
                            or not field and i >= 2 and labels[i-2].startswith("\\") and labels[i-2] not in _RELATIONS):
                        return None
            if not field and (boxes[i][3]-boxes[i][1] < .28*height or boxes[i][3] < top+.49*height):
                return None
            operand = True
        pieces.append(c)
        i += 1
    if operand and structured and not stack:
        return _special._join(pieces)
