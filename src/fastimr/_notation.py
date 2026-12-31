"""Positions and grammar for separated mathematical type."""
import re
import string

from . import _letters, _special

OTHER = "<reject>"
SIGNS = {"+", "-", "=", "<", ">", "/", r"\to", r"\simeq", r"\circ", r"\leftarrow", r"\hookrightarrow",
         r"\hookleftarrow", r"\Leftarrow", r"\Leftrightarrow", r"\ll", r"\gg"}
SIGNS.update("\\" + x for x in (*_special.BINARY.values(), *_special.RELATION.values()))
OPEN = {"(": ")", "[": "]", r"\{": r"\}"}
CLOSE = set(OPEN.values())
PUNCT = {".", ",", ";", ":", "?"}
_LETTERS = set(string.ascii_letters)
FUNCTIONS = set("sin cos tan log exp lim max min sup inf det dim ker".split())
ROMAN = re.compile(r"(?:Hom|Ext|Tor|Aut|End|Ker|[A-Z]{2}[a-z]{2,3})")
GREEK = {_letters.latex(c) for c in _letters.GREEK}
_DESCENDERS = {"f", "g", "j", "p", "q", "y", r"\beta", r"\gamma", r"\mu", r"\varphi", r"\rho"}


def _letter(label):
    return label in _LETTERS or label in GREEK or label.startswith(r"\math")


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
            and t-y <= 1.20*h and y+t >= b+d+(.26 if not descender else .13)*h):
        return "_"
    return ""


def roles(labels, boxes, top, height):
    """Place a script relative to its base, including any intervening primes."""
    base = None
    result = []
    for i, (label, box) in enumerate(zip(labels, boxes, strict=True)):
        x, y, r, b = box
        prev = result[-1] if result else ""
        if label == "'":
            if base is None or b > top+.58*height or y > top+.32*height:
                return None
            result.append("")
            continue
        if label == "|":
            base = None
            result.append("")
            continue
        # A comma between two raised letters belongs to the exponent.
        if (label == "," and prev == "^" and b <= top+.67*height and i+1 < len(labels)
                and _letter(labels[i-1]) and _letter(labels[i+1])
                and boxes[i+1][3] <= top+.71*height):
            result.append("^")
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
            if (role == "_" and not descender and not labels[base].startswith(r"\mathfrak")
                    and b < boxes[base][3]+.075*height):
                role = ""
            if (role == "^" and descender and y >= by-.08*height
                    and (b-y >= .5*height or label in GREEK)):
                role = ""
            if (role == "^" and labels[base] in CLOSE and y >= by-.03*height
                    and b > by+.53*size):
                role = ""
            if role == "_" and prev == "_" and b < boxes[i-1][3]-.12*height:
                role = ""
            # A capital following a descender can share a baseline even
            # when its top and bottom both sit higher than the letter.
            if (role == "^" and descender and label in string.ascii_uppercase
                    and b-y >= .92*size and b >= by+.62*size):
                role = ""
            if (role == "_" and label in _DESCENDERS and b-y >= .65*size
                    and y < by+.5*size and b <= bottom+.4*size):
                role = ""
            # A raised digit can be taller than a lowercase x.
            if (not role and label.isdigit() and i == base+1 and _letter(labels[base])
                    and x-boxes[base][2] <= .25*height and y <= by-.3*size
                    and b <= by+.4*size and b-y <= 1.33*size):
                role = "^"
            # A subscript figure may be taller than a lowercase base with
            # no ascender. At low resolution the drop can be just one pixel.
            if (not role and label.isdigit() and i == base+1 and _letter(labels[base])
                    and x-boxes[base][2] <= .36*size and y >= by+.06*size
                    and (b >= bottom+.055*size or (labels[base].startswith(r"\math")
                         and y >= by+.42*size and b >= bottom-.04*size))
                    and b-y <= 1.33*size):
                role = "_"
            # A closing delimiter already extends below the baseline.
            if (labels[base] in CLOSE and label.isdigit() and i == base+1
                    and y >= by+.4*size and b >= bottom-.04*size
                    and b-y <= .7*size and x-boxes[base][2] <= .33*height):
                role = "_"
            if prev and labels[i-1] in ("+", "-", ","):
                if prev == "_" and y >= top+.35*height or prev == "^" and b <= top+.66*height:
                    role = prev
            if label in SIGNS:
                # A sign is only a script when the adjacent script and its
                # position both support it. An asterisk may stand alone.
                if label == r"\ast" and b <= top+.57*height:
                    role = "^"
                elif (label in (r"\pm", r"\mp", r"\ast") and i+1 < len(labels)
                      and y > top+.50*height and boxes[i+1][3] < y
                      and min(r, boxes[i+1][2]) > max(x, boxes[i+1][0])):
                    role = "_"
                elif label in ("+", "-") and prev and (
                        (prev == "_" and (y >= top+.52*height or (
                            y >= top+.45*height and abs(b-boxes[i-1][3]) < .12*height)))
                        or (prev == "^" and b <= top+.55*height)):
                    role = prev
                else:
                    role = ""
            if prev == "_" and label not in SIGNS and y < boxes[base][1]-.12*height and b <= boxes[base][3]-.1*height:
                role = "^"
            # A full-height ascender after a subscript returns to the
            # baseline even when the base has a deep descender.
            if (prev == "_" and role == "^" and descender and b-y >= .68*height
                    and b >= by+.52*size):
                role = ""
            if (prev == "^" and _script(boxes[i-1], box, height, False) == "_"
                    and b-y <= .9*(boxes[i-1][3]-boxes[i-1][1]) and label not in SIGNS
                    and labels[i-1] not in SIGNS and b < boxes[base][3]):
                role = "^_"
            if role and prev == role and labels[i-1] not in SIGNS and labels[i-1] != "," and label not in SIGNS:
                inner = _script(boxes[i-1], box, height, False)
                if inner == "_" and b-y <= boxes[i-1][3]-boxes[i-1][1]+1:
                    role += "_"
        if not role:
            base = None if label in SIGNS else i
        result.append(role)
    return result


def _index(chars):
    if len(chars) == 3 and chars[1] == "," and _letter(chars[0]) and _letter(chars[2]):
        return True
    if len(chars) == 2 and all(c in _LETTERS or c in GREEK for c in chars):
        return True
    text = _special._join(chars)
    return bool(re.fullmatch(r"(?:[a-zA-Z0-9]{1,2}|[a-zA-Z0-9][+-][a-zA-Z0-9]|-[0-9]|"
                             r"\\[a-zA-Z]+|\\ast\\ast|[a-zA-Z]_\{[0-9a-zA-Z]\})", text))


def _function(labels, levels, start):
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
        if ROMAN.fullmatch(name):
            return r"\mathrm{" + name + "}", end-1
    if name == "id" and start and labels[start-1] == "=":
        return name, end-1
    return None


def compose(labels, levels, boxes, top, height):
    """Return LaTeX only when every glyph is accounted for in a complete span."""
    if not labels or levels is None or OTHER in labels or "?" in labels[:-1]:
        return None
    # Require visible separation between script and text baselines. A
    # capital followed by ordinary lowercase text is not an index.
    atoms = labels[:-1] if labels[-1] in PUNCT else labels
    greek = len(atoms) >= 2 and all(c in GREEK for c in atoms)
    sequence = len(atoms) >= 3 and len(atoms) % 2 == 1 and all(
        c == "," if i % 2 else _letter(c) for i, c in enumerate(atoms))
    if "|" not in labels and not greek and not any(c in SIGNS or c in OPEN or c in ",;:'!" for c in labels) and labels.count(".") < 3:
        if len(labels) > 4 and levels.count("") > 2:
            return None
        if not any(r for r in levels):
            return None
    # A tall ascender followed by lowercase text can look like a base
    # and index. In ordinary type their bottoms share the same baseline.
    if (len(atoms) in (2, 3) and levels[:len(atoms)] == [""] + ["_"]*(len(atoms)-1)
            and all(c in _LETTERS or c.isdigit() for c in atoms)
            and any(c in _LETTERS for c in atoms[1:])
            and all(abs(box[3]-boxes[0][3]) <= .06*height for box in boxes[1:len(atoms)])):
        return None
    if any(c.isdigit() and i and not levels[i] and (levels[i-1] or _letter(labels[i-1]))
           for i, c in enumerate(labels)):
        return None
    pieces, stack = [], []
    operand = False
    structured = greek or sequence
    letters = i = 0
    scripts = set()
    while i < len(labels):
        c = labels[i]
        level = levels[i]
        if level:
            if not operand or level in scripts or len(level) > 1:
                return None
            scripts.add(level)
            chars = [c]
            i += 1
            while i < len(labels) and levels[i].startswith(level):
                char = labels[i]
                chars.append(char if levels[i] == level else "_{" + char + "}")
                i += 1
            if not _index(chars):
                return None
            pieces.append(level + "{" + _special._join(chars) + "}")
            letters = 0
            structured = True
            continue
        if c != "'":
            scripts.clear()
        if c not in _LETTERS:
            letters = 0
        if c == "|":
            if stack and stack[-1] == c:
                if not operand:
                    return None
                stack.pop()
            else:
                stack.append(c)
                operand = False
            structured = True
        elif c in OPEN:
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
            if not operand and not (i == 0 and c in (r"\geq", r"\leq", "<", ">", "-")):
                return None
            operand = False
            structured = True
        elif c in ("'", "!"):
            if not operand or (i >= 2 and labels[i-2:i] == [c, c]):
                return None
            structured = True
        elif c == "." and labels[i:i+3] == ["."]*3:
            center = sum(a[1]+a[3] for a in boxes[i:i+3])/6
            # A comma on either side locates the baseline even in a
            # list whose final subscript has a deep descender.
            low = any(0 <= j < len(labels) and labels[j] == "," and center >= boxes[j][1]
                      for j in (i-1, i+3))
            c = r"\cdots" if center < top+.56*height and not low else r"\ldots"
            operand = structured = True
            i += 2
        elif c in PUNCT:
            if c == ":" and i == len(labels)-1 and labels[i-1] not in CLOSE and not levels[i-1]:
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
        elif (name := _function(labels, levels, i)):
            c, i = name
            letters = 0
            operand = True
        else:
            if c in _LETTERS:
                letters += 1
                if letters > 2:
                    return None
                if letters == 2:
                    # Adjacent lowercase factors are also common words.
                    # Require an equation and an independent math cue.
                    product = "=" in labels and ("(" in labels or any(levels))
                    if (labels[i-1].islower() and labels[i-1] != "d" and not product
                            or i >= 2 and labels[i-2].startswith("\\")):
                        return None
            if boxes[i][3]-boxes[i][1] < .28*height or boxes[i][3] < top+.49*height:
                return None
            operand = True
        pieces.append(c)
        i += 1
    if operand and structured and not stack:
        return _special._join(pieces)
