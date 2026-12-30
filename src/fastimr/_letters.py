"""Printed Greek and Latin letters in compact inline notation."""
import re

from . import _engine, _indices

# Use TeX's visual variants. The original CTC vocabulary puts each pair
# into one class and its class indices must remain stable.
GREEK = {c: name for c, name in _engine.COMMANDS.items() if c.isalpha()}
GREEK.update({"φ": "varphi", "ϕ": "phi", "ε": "varepsilon", "ϵ": "epsilon",
              "ϑ": "vartheta", "ϱ": "varrho", "ς": "varsigma", "ϖ": "varpi"})
SYMBOLS = _indices.SYMBOLS + "".join(GREEK)

_ATOM = r"(?:[a-zA-Z0-9]|\\[a-zA-Z]+)"
SCRIPT = re.compile(rf"({_ATOM}) *({_ATOM})? *([_^])\{{({_ATOM}(?: *{_ATOM})?)\}} *({_ATOM})?([.,]?)")
ARGUMENT = re.compile(rf"\({_ATOM} *\)")
FLAT = re.compile(rf"({_ATOM})(?: *{_ATOM} *{_ATOM})?")
CALL = re.compile(rf"({_ATOM})\(({_ATOM})? *\)([_^]\{{{_ATOM}\}})?([.,]?)")
_VARIANTS = {r"\varphi": r"\phi", r"\varepsilon": r"\epsilon", r"\vartheta": r"\theta",
             r"\varrho": r"\rho", r"\varpi": r"\pi", r"\varsigma": r"\sigma"}


def script_candidate(text):
    prefix, opening, arg = text.partition("(")
    if opening:
        return SCRIPT.fullmatch(prefix) if ARGUMENT.fullmatch(opening + arg) else None
    return SCRIPT.fullmatch(text) or FLAT.fullmatch(text)


def latex(chars):
    # Separate a control word from a following Latin letter, e.g. \mu i.
    result = ""
    for i, char in enumerate(chars):
        if i and chars[i-1] in GREEK and char.isascii() and char.isalpha():
            result += " "
        result += "\\" + GREEK[char] if char in GREEK else char
    return result


def _crop(ink, part):
    (x, y, w, h), _ = part
    return ink[y:y+h, x:x+w]


def _letter(guess, prediction, glyph):
    """Only promote a Greek glyph when the visual evidence is unambiguous."""
    char, score = prediction
    if char not in GREEK:
        return guess
    label = latex(char)
    if _VARIANTS.get(label) == guess and score >= .92:
        return label
    if score >= .995 and (char, guess) in {("ϵ", "e"), ("ϑ", "v"), ("ϕ", "O")}:
        return label
    if label == guess or score < .93:
        return guess
    if glyph[0] == _VARIANTS.get(label, label) and glyph[1] >= .30:
        return label
    return guess


def _mark(ink, parts, base, role, stop):
    x, y, w, h = parts[0][0]
    if x > .12*h or h < .49*len(ink) or w < .18*h:
        return None
    if stop:
        # Never include an adjacent stop in an index.
        separated = _indices.split_mark(ink, parts, stop, base)
        if not separated or separated[0] != role:
            return None
        return separated
    tail = ink[:, x+w:]
    box = _indices._box(tail > 65)
    if not box:
        return None
    l, t, r, b = box
    mark = tail[t:b, l:r]
    # An italic base can overhang the first letter. Restore its
    # left edge only when the separate boxes cover the whole mark.
    start = parts[1][0][0]
    if len(parts) <= 3 and x+w-.20*h <= start < x+w:
        top = min(p[0][1] for p in parts[1:])
        end = max(p[0][1]+p[0][3] for p in parts[1:])
        if top <= t and end >= b:
            mark = ink[top:end, start:x+w+r]
            t, b = top, end
    if (l > .50*h or r-l > 2.8*h or not .23*h <= b-t <= 1.15*h
            or min(r-l, b-t) < 3):
        return None
    if not role:
        if t <= y+.12*h and b < y+.72*h:
            role = "^"
        elif t > y+.35*h and b > y+1.05*h:
            role = "_"
        else:
            return None
    if role == "^":
        if t > y+.2*h or b > y+.82*h:
            return None
    elif t < y+.12*h or b < y+.84*h:
        return None
    # In T_{i}x the final x is on the baseline, even if it is smaller
    # than T. A genuine second subscript on a capital ends below it.
    if role == "_" and len(parts) == 3 and base[-1].isupper():
        _, top, _, height = parts[-1][0]
        if top + height <= y+1.06*h:
            return None
    return role, mark


class LetterReader(_indices.MarkClassifier):
    def __init__(self):
        super().__init__("letters.onnx", SYMBOLS)

    def call(self, ink, parts, match, classify):
        name, arg, script, stop = match.groups()
        if len(parts) != 4 + bool(script):
            return None
        inputs = [parts[0], parts[2]]
        guesses = self.read_many([_crop(ink, p) for p in inputs])
        glyphs = classify(inputs)
        new_name = _letter(name, guesses[0], glyphs[0])
        new_arg = _letter(arg, guesses[1], glyphs[1])
        if not new_arg:
            return None
        if not arg and (guesses[1][1] < .98 or latex(guesses[0][0]) != name):
            return None
        if (name, arg) == (new_name, new_arg):
            if (not script and any(c in GREEK for c, _ in guesses)
                    and all(latex(c) == text and p >= .95
                            for (c, p), text in zip(guesses, (name, arg), strict=True))):
                return match[0], min(p for _, p in guesses)
            return None
        if script:
            (x, y, w, h), _ = parts[3]
            (a, b, _, v), _ = parts[4]
            if (a < x+w-1 or v > .75*h or (b > y+.35*h) != script.startswith("_")
                    or classify(parts[4:])[0][0] != script[2:-1]):
                return None
        scores = [p for (_, p), old, new in zip(guesses, (name, arg), (new_name, new_arg), strict=True)
                  if old != new]
        return new_name + "(" + new_arg + ")" + (script or "") + stop, min(scores)

    def script(self, ink, parts, match, confidence, classify):
        if len(parts) < 2 or len(parts) > 5:
            return None
        flat = match.re is FLAT
        if flat:
            if len(parts) != 3:
                return None
            base, before, role, index, extra, stop = match[1], None, None, "", None, ""
        else:
            base, before, role, index, extra, stop = match.groups()
        split = _mark(ink, parts, base, role, stop)
        if not split:
            return None
        role, mark = split
        x, _, w, h = parts[0][0]
        # Independent views of the complete index and of each component.
        crops = [_crop(ink, parts[0]), mark]
        if len(parts) == 3 and not stop and parts[1][0][0] >= x+w-.20*h:
            crops.extend(_crop(ink, p) for p in parts[1:])
        body, (pair, score), *letters = self.read_many(crops)
        glyph, = classify(parts[:1])
        name = _letter(base, body, glyph)
        if name != base:
            if (not (before or extra) and score >= .80
                    and latex(pair).replace(" ", "") == index.replace(" ", "")):
                return name + role + "{" + latex(pair) + "}" + stop, min(body[1], score)
        if not ((latex(body[0]) == name and body[1] >= .75) or (glyph[0] == name and glyph[1] >= .85)):
            return None
        if flat:
            if (len(letters) != 2 or pair != "".join(c for c, _ in letters)
                    or min(score, body[1], *(p for _, p in letters)) < .93
                    or any(len(c) != 1 for c, _ in letters)):
                return None
        if letters and all(len(c) == 1 and c.isalpha() for c, _ in letters):
            both = "".join(c for c, _ in letters)
            strength = min(p for _, p in letters)
            if pair == both:
                score = max(score, strength)
            elif strength >= .96 and score < .90:
                pair, score = both, strength
            elif strength >= .90 and (pair.lower() != both.lower() or score < .95):
                # Prefer the whole mark for case, where relative height matters.
                return None
        if not pair.isalpha() or score < .90:
            return None
        if len(pair) == 1:
            if pair not in GREEK or before or extra or score < .98:
                return None
        elif len(pair) != 2 or mark.shape[1] < .67 * mark.shape[0]:
            return None
        rendered = latex(pair)
        if before and latex(pair[0]) != before:
            return None
        if extra and not (latex(pair[-1]) == extra or score >= .99):
            return None
        if confidence >= .95 and rendered.replace(" ", "") != index.replace(" ", "") and score < .99:
            return None
        return name + role + "{" + rendered + "}" + stop, score
