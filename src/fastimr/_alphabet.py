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
_FACTOR = r"(?:[a-zA-Z]|\\[a-zA-Z]+)"
_CALCULUS = re.compile(r"\\(?:partial|nabla)(?![a-zA-Z])\s*" + _FACTOR
                       + r"[.,;]?|\\int(?![a-zA-Z])(?:[_^]\{[a-zA-Z0-9]\}){0,2}\s*"
                       + _FACTOR + r"?(?:d" + _FACTOR + r")?[.,;]?")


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
        self._special = None
        self._detail = None
        self.indices = _indices.IndexReader()
        self.letters = _letters.LetterReader()

    def recover(self, image, original=""):
        """Read a complete marked span, even when the sequence model abstains."""
        if self._marks is None:
            from ._marks import MarkReader
            self._marks = MarkReader(self)
        return self._marks.read(image, original)

    def symbol(self, image):
        """Check one pre-segmented suspect mark, never a word or a formula.

        The caller must rule out addresses, prices and section references
        in context. A currency or section sign in the ink vetoes a match.
        """
        from . import _notation, _print, _print_segments, _variants

        ink = _print_segments._normalize(image)
        if ink is None:
            return None
        views = []
        for threshold in (65, 145):
            mask = ink > threshold
            rows, cols = np.nonzero(mask)
            if not len(rows):
                return None
            left, right = cols.min(), cols.max()+1
            top, bottom = rows.min(), rows.max()+1
            h, w = bottom-top, right-left
            if h < 9 or w < 5 or not .23*h <= w <= 2.2*h:
                return None
            # Fine hairlines of letters such as a, P and Q can disappear
            # in the darker view. Require a single intact silhouette in
            # the light view and agreement of all three classifications.
            area = mask[top:bottom, left:right]
            if not views and not (area.any(axis=0).all() and area.any(axis=1).all()):
                return None
            views.append(ink[top:bottom, left:right])
        views.append(np.where(views[0] > 100, 255, 0).astype(np.uint8))
        if self._print is None:
            self._print = _print.PrintReader()
        scores, _ = self._print.model.predict(views)
        index = scores[0].argmax()
        confidence = float(scores[:, index].min())
        text = _print.LABELS[index]
        if (confidence < .97 or not (_notation._letter(text)
                or text in (r"\partial", r"\int", r"\infty", r"\in", r"\notin", r"\nabla",
                            r"\sum", r"\prod", r"\times", r"\pm", r"\subset", r"\supset"))):
            return None
        variants = self._print.variants.predict(views, protect_prose=True)
        if not variants:
            return None
        # A lunate epsilon can have the same three strokes as a set
        # relation. Leave it for the surrounding expression to resolve.
        if text == r"\in" and any(s in "εϵ" and p >= .65 for s, p in variants):
            return None
        if text in ("x", "X", "y", "Y", r"\chi"):
            styled = _variants.variant(text, *variants[0])
            if styled and all(_variants.variant(text, *v) == styled for v in variants[1:]):
                text = styled
            else:
                text = _variants.confirmed_weight(text, variants) or text
        return text, confidence

    def confirm_symbol(self, image, original, confidence):
        """Check a weak one-symbol reading after the caller's math gate."""
        from . import _notation

        if (image is None or confidence >= .95 or not original
                or not (original in _notation.GREEK or original == r"\partial"
                        or len(original) == 1 and original.isalnum())):
            return None
        match = self.symbol(image)
        if not match or match[1] < .98 or not _notation._letter(match[0]):
            return None
        # A narrow stroke can be intermittent at the original resolution.
        # Re-segment at a second pitch before overriding a sequence reading.
        size = round(1.35*image.width), round(1.35*image.height)
        other = self.symbol(image.resize(size, Image.Resampling.LANCZOS))
        if other and other[0] == match[0] and other[1] >= .98:
            return match[0], min(match[1], other[1])
        return None

    def _confirm(self, image, text, *, scale=None):
        """Repeat the segmentation at a different scan pitch."""
        height = round(image.height * (scale or (.63 if image.height >= 35 else 1.55)))
        if not 10 <= height <= 180:
            return 0.
        width = round(image.width * height / image.height)
        if not 6 <= width <= 1800:
            return 0.
        view = image.convert("L").resize((width, height), Image.Resampling.LANCZOS)
        other = self._print._vote(view, None)
        return other[1] if other and other[0] == text else 0.

    def _calculus(self, image, text, score):
        """Check a compact operator using the independent symbol network."""
        if score < .94 or not _CALCULUS.fullmatch(text):
            return None
        from . import _print_segments, _special

        ink = _print_segments._normalize(image)
        if ink is None:
            return None
        boxes = next(iter(_print_segments._views(ink)), ())
        if len(boxes) < 2:
            return None
        x, y, r, b = boxes[0]
        if b-y < 10 or b-y < .64*(max(v[3] for v in boxes) - min(v[1] for v in boxes)):
            return None
        if self._special is None:
            self._special = _special.SpecialReader(Path(__file__).with_name("models"))
        (sign, support), = self._special.classify([ink[y:b, x:r]])
        if sign not in "∂∫∇" or not text.startswith(_special.tex(sign)) or support < .96:
            return None
        confirmation = self._confirm(image, text)
        if confirmation < .90 and score >= .98 and image.height >= 35:
            # Shrinking an already thin operator can change the measured
            # baseline. Recheck the contour at a higher pitch instead.
            confirmation = self._confirm(image, text, scale=1.3)
        if confirmation >= .90:
            return text, min(score, support, confirmation)
        return None

    def printed(self, image, original="", *, gated=False, alternatives=(), sequence=False,
                original_confidence=1.):
        """Offer a complete print reading when it adds reliable structure.

        Set gated only for crops accepted by the inline math classifier.
        For strong readings pass only high-confidence alternatives.
        Set sequence when the original came from a FastIMR sequence reader.
        Supply original_confidence only for the corresponding model reading.
        """
        from ._print import PrintReader
        from ._print_choice import accept, verify_symbols

        if self._print is None:
            self._print = PrintReader()
        result = self._print.read(image, hint=original if gated or sequence else "")
        if (result and result[0] != original and _CALCULUS.fullmatch(result[0])
                and not re.search(r"\\(?:frac|sqrt|math[a-z]+|overline)\{|[=<>]", original)
                and original.count("_") + original.count("^") <= 1):
            checked = self._calculus(image, *result)
            if checked or not original:
                return checked
        if result and (accept(original, *result, gated=gated, alternatives=alternatives,
                              sequence=sequence, original_confidence=original_confidence)
                       or (gated or sequence) and result[1] >= .98 and _baseline_x(image, original, result[0])):
            return result
        if (result and (gated or sequence) and verify_symbols(original, *result, original_confidence)
                and self._confirm(image, result[0]) >= .90):
            return result
        if gated and (not result or result[1] < .75):
            return self.confirm_symbol(image, original, original_confidence)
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
