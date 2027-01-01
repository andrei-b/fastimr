"""Independent visual checks for short inline notation."""
from pathlib import Path
import re
import string

import numpy as np
from PIL import Image, ImageOps

from . import _engine, _indices, _letters, _spatial

STYLES = {"mathbb": string.ascii_uppercase, "mathcal": string.ascii_uppercase,
          "mathfrak": string.ascii_letters}
LABELS = (tuple(string.ascii_letters + string.digits)
          + tuple("\\" + cmd for cmd in _engine.COMMANDS.values())
          + tuple("\\" + style + "{" + c + "}" for style, chars in STYLES.items() for c in chars))
_CALL = re.compile(r"([a-zA-Z]{1,2})([_^]\{[a-zA-Z0-9]\}[a-zA-Z]?)?\(([a-zA-Z0-9])\)")
_BINARY = re.compile(r"([a-zA-Z0-9])([+=])([a-zA-Z0-9])")
_RELATION = re.compile(r"([a-zA-Z0-9]) ?(\\(?:in|leq|geq|times)) ([a-zA-Z0-9])")
_PRIME = re.compile(r"([a-zA-Z])'")


def _styled(label):
    return label.startswith("\\math")


def _ink(image):
    gray = ImageOps.autocontrast(image.convert("L"))
    bounds = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not bounds:
        return None
    ink = ImageOps.invert(gray.crop(bounds))
    if ink.height < 12 or ink.width > 5 * ink.height:
        return None
    if ink.height > 80:
        ink = ink.resize((max(1, round(80 * ink.width / ink.height)), 80), Image.Resampling.BILINEAR)
    return np.asarray(ink)


def _minus(ink):
    """Only collapse an alleged equality with one solid, isolated horizontal stroke."""
    mask = ink > 45
    edges = np.flatnonzero(np.diff(np.pad(mask.any(axis=0), 1)))
    if len(edges) != 6:
        return False
    _, left, x, end, right, _ = edges
    bar = mask[:, x:end]
    rows = np.flatnonzero(bar.any(axis=1))
    w = end-x
    return (min(x-left, right-end) >= 2 and w >= .45*len(mask)
            and rows[-1]-rows[0]+1 <= .19*w and .15*len(mask) < rows.mean() < .80*len(mask)
            and bar[rows[0]:rows[-1]+1].mean() >= .65)


def _baseline_x(image, original, reading):
    """Distinguish a lowercase x from a descending chi before a relation."""
    plain = "".join(reading.split())
    if not re.fullmatch(r"x(?:[=<>]|\\(?:neq|leq|geq))\d[.,;]?", plain):
        return False
    if "".join(original.split()) != r"\chi" + plain[1:]:
        return False
    ink = _ink(image)
    if ink is None:
        return False
    mask = ink > 80
    edges = np.flatnonzero(np.diff(mask.any(axis=0), prepend=False, append=False))
    if len(edges) != (8 if plain[-1] in ".,;" else 6):
        return False
    first = np.flatnonzero(mask[:, edges[0]:edges[1]].any(axis=1))
    digit = np.flatnonzero(mask[:, edges[4]:edges[5]].any(axis=1))
    h = digit[-1]-digit[0]+1
    return (h >= 12 and .48*h <= first[-1]-first[0]+1 <= .83*h
            and abs(first[-1]-digit[-1]) <= .10*h)


def _role(box, script):
    x, y, w, h = box
    a, b, u, v = script
    if a < x + .65*w or v > .92*h or u > 1.4*w:
        return None
    if b+v < y+.72*h and b <= y+.18*h:
        return "^"
    if b > y+.30*h and b+v >= y+h:
        return "_"
    return None


def _curved(ink, box, opening):
    x, y, w, h = box
    if not .14*h <= w <= .48*h or h < .70*len(ink):
        return False
    mask = ink[y:y+h, x:x+w] > 65
    if mask.all(axis=0).any():  # Straight stem of a square bracket.
        return False
    rows, cols = np.nonzero(mask)
    ends = cols[(rows < .22*h) | (rows > .78*h)]
    middle = cols[(rows > .34*h) & (rows < .66*h)]
    if not len(ends) or not len(middle):
        return False
    delta = ends.mean() - middle.mean()
    return (delta if opening else -delta) > .12*w


def parentheses(ink, left, right):
    return _curved(ink, left, True) and _curved(ink, right, False)


class InlineVerifier:
    """Check individual glyphs, only in spans with an unambiguous layout."""

    def __init__(self):
        self.model = None
        self._marks = None
        self._print = None
        self._detail = None
        self.indices = _indices.IndexReader()
        self.letters = _letters.LetterReader()

    def recover(self, image, original=""):
        """Read a complete marked span, even when the sequence model abstains."""
        if self._marks is None:
            from ._marks import MarkReader
            self._marks = MarkReader(self)
        return self._marks.read(image, original)

    def printed(self, image, original="", *, gated=False, alternatives=(), sequence=False,
                original_confidence=1.):
        """Offer a complete print reading when it adds reliable structure.

        Set gated only for crops accepted by the inline math classifier.
        For strong readings pass only high-confidence alternatives.
        Set sequence when the original came from a FastIMR sequence reader.
        Supply original_confidence only for the corresponding model reading.
        """
        from ._print import PrintReader
        from ._print_choice import accept

        if self._print is None:
            self._print = PrintReader()
        result = self._print.read(image, hint=original if gated or sequence else "")
        if result and (accept(original, *result, gated=gated, alternatives=alternatives,
                              sequence=sequence, original_confidence=original_confidence)
                       or (gated or sequence) and result[1] >= .98 and _baseline_x(image, original, result[0])):
            return result
        return None

    def _classify(self, parts):
        if self.model is None:
            self.model = _spatial.session(Path(__file__).with_name("models") / "alphabet.onnx")
            if self.model.get_modelmeta().custom_metadata_map.get("labels") != " ".join(LABELS):
                raise ValueError("Incompatible inline alphabet")
        pixels = np.stack([p for _, p in parts])[:, None]
        scores, = self.model.run(None, {"ink": pixels})
        return [(LABELS[s.argmax()], float(s.max())) for s in scores]

    def _letter_check(self, image, text):
        """Only change a confirmed confusable, preserving the rest of the notation."""
        call = re.fullmatch(r"([a-zA-Z])\(([xzZL])\)", text)
        symbol = re.fullmatch(r"([ZLxz])([_^]\{[a-zA-Z0-9]\})?", text)
        if not (call or symbol):
            return None
        try:
            pixels = _engine.prepare(image)
        except ValueError:
            return None
        if self._detail is None:
            self._detail = _spatial.session(Path(__file__).with_name("models") / "inline-detail.onnx")
            _engine.validate_detail(self._detail)
        # Restoring a broken serif at one contrast can fuse an adjacent
        # stem at another. Use the source and normalized ink independently.
        views = [(pixels, 85), (pixels, 65)]
        native = _ink(image)
        if native is not None:
            views.insert(0, (native[None] / 255, 72))
        for view, threshold in views:
            parts = _engine.separate_glyphs(view, threshold)
            if call:
                if len(parts) != 4 or not parentheses(np.rint(view[0]*255).astype(np.uint8),
                                                      parts[1][0], parts[3][0]):
                    continue
                original, glyph = call[2], parts[2]
            else:
                if len(parts) != (2 if symbol[2] else 1):
                    continue
                if symbol[2] and not any("_^"[role-1] == symbol[2][0]
                                         for role, _ in _engine.script_candidates(parts)):
                    continue
                original, glyph = symbol[1], parts[0]
            (label, score), = _engine.read_details(self._detail, [glyph])
            lower_z = original == "Z" and label == "z"
            if lower_z and score < .998:
                continue
            if not lower_z and (score < .98 or original+label not in ("xz", "zx", "ZL", "LZ")):
                continue
            (check, strength), = self._classify([glyph])
            if check == label and strength >= (.995 if lower_z else .80):
                return (call[1]+"("+label+")" if call else label+text[1:]), min(score, strength)
        return None

    def check(self, image, text, confidence, alternatives=()):
        """Return (LaTeX, score) after correction or corroboration, otherwise None."""
        pair = _engine.PAIR_TEXT.fullmatch(text)
        call = _CALL.fullmatch(text)
        binary = _BINARY.fullmatch(text)
        prime = _PRIME.fullmatch(text)
        relation = _RELATION.fullmatch(text)
        candidate = _indices.CANDIDATE.fullmatch(text)
        script = _letters.script_candidate(text)
        function = _letters.CALL.fullmatch(text)
        if image is None or confidence < .35 or not (binary or call or relation or candidate or script or function):
            return None
        verified = self._letter_check(image, text)
        if verified:
            return verified
        ink = _ink(image)
        if ink is None:
            return None
        if binary and binary[2] == "=":
            if _minus(ink):
                return binary[1] + "-" + binary[3], confidence
            return None
        parts = _engine.separate_glyphs(ink[None] / 255, 65)
        if relation:
            if len(parts) == 3 and .60 <= confidence < .80:
                glyphs = self._classify(parts)
                if all(label == char and score >= .98
                       for (label, score), char in zip(glyphs, relation.groups(), strict=True)):
                    return text, min(score for _, score in glyphs)
            return None
        if binary:
            if len(parts) != 3 or confidence >= .90:
                return None
            (left, a), (right, b) = self._classify([parts[0], parts[2]])
            if (min(a, b) >= .99 and left.isalnum() and right.isalnum()
                    and (left == binary[1]) != (right == binary[3])):
                return left + "+" + right, min(a, b)
            return None
        if (function and len(parts) >= 4
                and parentheses(ink, parts[1][0], parts[3][0])):
            checked = self.letters.call(ink, parts, function, self._classify)
            if checked:
                return checked
        if (script and len(script[0]) < len(text) and len(parts) >= 5 and confidence >= .60
                and parentheses(ink, parts[-3][0], parts[-1][0])):
            # Check the index on the function name separately from its argument.
            prefix = ink[:, :parts[-3][0][0]]
            checked = self.letters.script(prefix, parts[:-3], script, confidence, self._classify)
            if checked:
                return checked[0] + text[len(script[0]):], min(confidence, checked[1])
        if call:
            if confidence < .65 or len(parts) < 4:
                return None
            before, after = parts[-3][0], parts[-1][0]
            if call[2] and len(call[1]) == 1 and parentheses(ink, before, after):
                prefix = _indices.CANDIDATE.fullmatch(call[1] + call[2])
                if prefix:
                    checked = self.indices.check(ink[:, :before[0]], parts[:-3], prefix,
                                                 confidence, self._classify)
                    if checked:
                        return checked[0] + "(" + call[3] + ")", min(confidence, checked[1])
            if call[2] and not call[2].endswith("}"):
                return None
            if confidence < .70 or len(parts) != len(call[1]) + bool(call[2]) + 3:
                return None
            if any(w > .5*h or h < .70*len(ink) for _, _, w, h in (before, after)):
                return None
            chars = call[1] + call[3]
            glyphs = self._classify(parts[:len(call[1])] + [parts[-2]])
            if len(call[1]) == 1 and not call[2] and call[1].lower() in "acemnorsuvwxz":
                # Similar lowercase and capital shapes need a height reference.
                (name, a), (arg, b) = glyphs
                if (name.lower() == call[1].lower() and arg == call[3] and a >= .85 and b >= .98
                        and parts[0][0][3] > .73*max(before[3], after[3])
                        and (confidence < .80 or call[1].islower())):
                    return call[1].upper() + "(" + arg + ")", min(a, b)
            if confidence < .80:
                return None
            tokens = list(chars)
            for i, (label, score) in enumerate(glyphs):
                if _styled(label) and score >= .985 and label[-2] == chars[i]:
                    tokens[i] = label
                    confidence = min(confidence, score)
            if tokens != list(chars):
                return "".join(tokens[:-1]) + (call[2] or "") + "(" + tokens[-1] + ")", confidence
            return None
        if candidate:
            checked = self.indices.check(ink, parts, candidate, confidence, self._classify)
            if checked:
                return checked
        if script and script[0] == text:
            checked = self.letters.script(ink, parts, script, confidence, self._classify)
            if checked:
                return checked
        if not (pair or prime) or len(parts) != 2:
            return None
        base, mark = (p[0] for p in parts)
        role = _role(base, mark)
        if not role or role != (pair[2] if pair else "^"):
            return None
        (body, a), (index, b) = self._classify(parts)
        if prime:
            # A real prime has no detached dot above its stem.
            x, y, w, h = mark
            rows = (ink[y:y+h, x:x+w] > 65).any(axis=1)
            if (body == prime[1] and index in ("i", "j") and a > .98 and b > .70
                    and h > .4*base[3] and not rows.all()):
                return body + "^{" + index + "}", min(a, b)
            return None
        suffix = role + "{" + pair[3] + "}"
        if (_styled(body) and confidence >= .70
                and (a >= .98 or (body[-2] == pair[1] and a >= .90 and index == pair[3] and b >= .98))):
            # Require the underlying character in the sequence beam and never
            # change its index at the same time as its alphabet.
            if body[-2] == pair[1] or (body[-2]+suffix in alternatives and index == pair[3] and b > .85):
                return body + suffix, min(confidence, a)
        # Some alphabets are absent from the script vocabulary. Require the
        # exact index and a second segmentation before replacing an unknown base.
        if _styled(body) and a >= .998 and index == pair[3] and b >= .98:
            retry = _engine.separate_glyphs(ink[None] / 255, 35)
            if len(retry) == 2 and _role(retry[0][0], retry[1][0]) == role:
                (other, score), (mark2, score2) = self._classify(retry)
                if other == body and mark2 == index and min(score, score2) >= .95:
                    return body + suffix, min(a, b, score, score2)
        if confidence < .70 and body == pair[1] and index == pair[3] and min(a, b) >= .95:
            return text, min(a, b)
        return None
