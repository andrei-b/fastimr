"""Independent visual evidence for printed math operators."""
from collections import defaultdict
import re
import string

import numpy as np
from PIL import Image

from . import _engine, _indices, _letters, _line, _selector, _spatial

BINARY = dict(zip("⊕⊗×÷∗±∓∩∪∧∨♯",
                  "oplus otimes times div ast pm mp cap cup wedge vee sharp".split(), strict=True))
RELATION = dict(zip("∈∉⊂⊃⊆⊇≤≥≠∼≈≅≡∝⊥→↦⇒↔⟶",
                    ("in notin subset supset subseteq supseteq leq geq neq sim approx cong "
                     "equiv propto perp rightarrow mapsto Rightarrow leftrightarrow longrightarrow").split(),
                    strict=True))
SPECIAL = {**BINARY, **RELATION, "ℓ": "ell", "∞": "infty", "∂": "partial", "∇": "nabla",
           "∅": "emptyset", "∀": "forall", "∃": "exists", "∑": "sum", "∏": "prod", "∫": "int"}
LABELS = string.ascii_letters + string.digits + "+-=<>[](){}|/#" + "".join(_letters.GREEK) + "".join(SPECIAL) + "?"


def tex(char):
    if char in SPECIAL:
        return "\\" + SPECIAL[char]
    if char in "{}#":
        return "\\" + char
    return _letters.latex(char)


class SpecialReader:
    """Read column-separated signs without modifying the line vocabulary."""

    def __init__(self, models):
        self.models = models
        self.model = None
        self.fragments = None
        self.scan = None
        self._formula = None
        self.indices = _indices.IndexReader()

    @property
    def formula(self):
        if self._formula is None:
            from ._formula import FormulaReader

            self._formula = FormulaReader(self.models)
        return self._formula

    def classify(self, images):
        if not images:
            return []
        if self.model is None:
            self.model = _spatial.session(self.models / "special.onnx")
            if self.model.get_modelmeta().custom_metadata_map.get("labels") != " ".join(LABELS):
                raise ValueError("Incompatible FastIMR special symbol vocabulary")
        pixels = np.stack([_engine.fit_glyph(ink) for ink in images])[:, None]
        scores, = self.model.run(None, {"ink": pixels})
        return [(LABELS[row.argmax()], float(row.max())) for row in scores]

    def operators(self, images):
        predictions = self.classify(images)
        # Some books use very flat wedges and tightly spaced double strokes.
        # Check a second aspect ratio only on uncertain operator shapes.
        positions, views = [], []
        for i, (ink, (char, score)) in enumerate(zip(images, predictions, strict=True)):
            h, w = ink.shape
            if min(h, w) < 6 or score >= .98:
                continue
            if 1.35 < w/h < 2.15:
                height = w
            elif .88 < w/h < 1.2 and char in "<>≤≥":
                height = round(1.2*w)
            else:
                continue
            views.append(np.asarray(Image.fromarray(ink).resize((w, height))))
            positions.append(i)
        for i, (c, score) in zip(positions, self.classify(views), strict=True):
            orig, confidence = predictions[i]
            if score >= .90 and score > confidence and (
                    (c in "∧∨" and confidence < .80) or (c in "≤≥" and orig in "<>≤≥")):
                predictions[i] = c, score
        return predictions

    def glyphs(self, image, threshold=65):
        if image is None or min(image.size) < 10 or image.width > 8192 or image.height > 512:
            return []
        ink = 255 - np.asarray(image.convert("L"))
        mask = ink > threshold
        edges = np.flatnonzero(np.diff(mask.any(axis=0), prepend=False, append=False))
        if not 6 <= len(edges) <= 192:
            return []
        boxes, images = [], []
        for x, end in edges.reshape(-1, 2):
            rows = np.flatnonzero(mask[:, x:end].any(axis=1))
            top, bottom = rows[0], rows[-1]+1
            boxes.append((x, top, end, bottom))
            images.append(ink[top:bottom, x:end])
        return [(box, c, score) for box, (c, score) in zip(boxes, self.operators(images), strict=True)]

    def refine(self, images, answers):
        """Retry uncertain operands only after confirming a special operator."""
        from . import _scan

        positions, views = [], []
        for i, (im, answer) in enumerate(zip(images, answers, strict=True)):
            if (answer and answer[1] >= .95) or im.width > 8*im.height:
                continue
            for height in (20, 24, 28):
                pixels = _line.prepare(im, height)
                if pixels is not None:
                    positions.append(i)
                    views.append(pixels)
        if not views:
            return answers
        if self.scan is None:
            self.scan = _scan.ScanReader(self.models / "inline-scan.onnx")
        votes = defaultdict(list)
        for i, (text, score, _) in zip(positions, self.scan.model.read(views, decoder=_scan.decode), strict=True):
            if score >= .8 and _TERM.fullmatch(text):
                votes[i, text].append(score)
        for (i, text), scores in votes.items():
            previous = answers[i]
            if len(scores) >= 2 and max(scores) >= .95 and (not previous or
                    previous[0] == text or (len(scores) == 3 and previous[1] < .90)):
                answers[i] = text, max(scores)
        return answers

    def _operands(self, images):
        if self.fragments is None:
            self.fragments = _line.LineReader(self.models / "fragments.onnx")
            self.adapted = _line.LineReader(self.models / "adapted.onnx")
            self.selector = _selector.Selector(self.models / "display-selector.json")
        crops = [_line.Crop.make(im) for im in images]
        if any(c is None for c in crops):
            return []
        groups = _selector.candidates(self.fragments, crops, self.adapted)
        answers = [self.selector.choose(group, fragment=True) for group in groups]
        return self.refine(images, answers)

    def _negative_powers(self, image, glyphs, *, retry=True):
        """Check a raised minus and digit together before reading the baseline."""
        groups = list(glyphs)
        changed = False
        for i in range(len(groups)-2, 0, -1):
            (x, y, end, stop), sign, score = groups[i]
            if sign != "-" or score < .60:
                continue
            (_, top, right, bottom), base, _ = groups[i-1]
            (left, upper, edge, lower), digit, strength = groups[i+1]
            h = bottom-top
            if (not base.isalpha() or x-right > .32*h or left-end > .32*h
                    or not .28*h <= end-x <= .95*h or stop-y > .30*(end-x)
                    or not .30*h <= lower-upper <= .82*h or upper > top+.10*h
                    or not top-.10*h <= lower <= top+.65*h or not upper <= y < stop <= lower):
                continue
            # Never split a longer superscript into a power and a baseline digit.
            if i+2 < len(groups) and groups[i+2][0][3] <= top+.70*h:
                continue
            mark = 255 - np.asarray(image.crop((x, upper, edge, lower)).convert("L"))
            if not _indices._minus_digit(mark):
                continue
            (label, confidence), = self.indices.read_many([mark])
            if confidence < .95 or not re.fullmatch(r"-[0-9]", label):
                continue
            if strength >= .80 and digit != label[1]:
                # In a coarse scan the 1 may be just a solid stem. An operator
                # prediction on that stem cannot outweigh the full index.
                if (digit.isalnum() or label != "-1" or edge-left > .35*(lower-upper)
                        or (mark[:, left-x:] > 65).mean() < .90):
                    continue
            groups[i:i+2] = [((x, upper, edge, lower), label, confidence)]
            changed = True
        if not changed:
            return None
        # A clipped stroke at the left crop edge may precede the first operand.
        (x, y, end, stop), _, score = groups[0]
        height = max(box[3]-box[1] for box, _, _ in groups)
        if (x == 0 and end < .07*height and stop-y < .5*height
                and groups[1][0][0]-end > .2*height and score < .94):
            groups = groups[1:]
        answer = _compact(groups)
        if not answer and retry and height < 32:
            # At book resolution a faint bridge can join a parenthesis and
            # its argument. Only retry after verifying an actual exponent.
            return self._negative_powers(image, self.glyphs(image, threshold=96), retry=False)
        return answer

    def read(self, image, original):
        """Keep all operands or defer to the original whole-line prediction."""
        if image is None:
            return original
        glyphs = self.glyphs(image)
        if not glyphs:
            return original
        if any(c == "-" for _, c, _ in glyphs) and not (original and r"\math" in original[0]):
            recovered = self._negative_powers(image, glyphs)
            if recovered:
                return recovered
        if image.width < 1.6*image.height:
            return original
        if any(c in "♯ℓ∂∇∅∞±∓" and score >= .98 for _, c, score in glyphs):
            recovered = _compact(glyphs)
            if recovered:
                return recovered

        top = min(box[1] for box, _, _ in glyphs)
        height = max(box[3] for box, _, _ in glyphs) - top
        cuts = []
        for i in range(1, len(glyphs)-1):
            (x, y, end, stop), c, score = glyphs[i]
            if c not in BINARY and c not in RELATION:
                continue
            gap = min(x-glyphs[i-1][0][2], glyphs[i+1][0][0]-end)
            if (score < .85 or gap < max(2, .08*height) or end-x < .36*height
                    or abs((y+stop)/2-top-.5*height) > .25*height):
                continue
            cuts.append(i)
        if not cuts or len(cuts) > 24:
            return original
        signs = [glyphs[k][1] for k in cuts]
        # The scientific reader owns long arrow sequences and annotated arrows.
        if all(c in "→⟶⇒↦↔" for c in signs):
            return original
        previous = self._segments(image, original, glyphs, cuts, signs)
        if len(glyphs) < 9 or (len(signs) < 2 and not any(c == "=" for _, c, _ in glyphs)):
            return previous
        # Do not discard existing Greek letters, script styles or sentence
        # punctuation just to rediscover the same sequence of operators.
        if previous:
            from ._formula import SIGNS, tokens

            existing = [t for t in tokens(previous[0]) if t in SIGNS]
            if existing == signs or any(cmd in previous[0] for cmd in (r"\math", r"\longrightarrow")):
                return previous
        return self.formula.chain(image, signs) or previous

    def _segments(self, image, original, glyphs, cuts, signs):
        if original:
            commands = re.findall(r"\\[a-zA-Z]+", original[0])
            if len(cuts) < 2 or all(tex(c) in commands for c in signs):
                return original
        if len(cuts) == 1 and (glyphs[cuts[0]][2] < .99 or signs[0] in "×∗∧∨"):
            return original
        ranges = [(i+1, j) for i, j in zip([-1, *cuts], [*cuts, len(glyphs)])]
        if any(b <= a or b-a > 12 for a, b in ranges):
            return original
        pieces = [image.crop((glyphs[a][0][0], 0, glyphs[b-1][0][2], image.height))
                  for a, b in ranges]
        answers = self._operands(pieces)
        if not answers:
            return original
        parts, scores = [], []
        for j, ((a, b), answer) in enumerate(zip(ranges, answers, strict=True)):
            _, c, score = glyphs[a]
            if b == a+1 and score >= .99 and (c.isalnum() or c in "∂∞∅"):
                answer = tex(c), score
            if (not answer or answer[1] < .85 or not _TERM.fullmatch(answer[0])):
                return original
            if j:
                _, c, score = glyphs[cuts[j-1]]
                parts.append(tex(c))
                scores.append(score)
            parts.append(answer[0])
            scores.append(answer[1])
        return _join(parts), min(scores)


_ATOM = r"(?:[a-zA-Z0-9]|\\[a-zA-Z]+)(?:[_^]\{[a-zA-Z0-9]\})?"
_FACTOR = rf"{_ATOM}(?:\({_ATOM}\))?"
_TERM = re.compile(rf"{_FACTOR}(?:[+=\-]?{_FACTOR}){{0,2}}")


def _join(parts):
    result = ""
    for part in parts:
        if result and part[0] in string.ascii_letters and re.search(r"\\[a-zA-Z]+$", result):
            result += " "
        result += part
    return result


def _compact(glyphs):
    """Verify every glyph in a compact expression with a distinctive math sign."""
    if len(glyphs) > 48:
        return None
    depth, run = 0, 0
    parts, scores = [], []
    operand = connected = False
    for i, ((x, y, end, stop), char, score) in enumerate(glyphs):
        if i == len(glyphs)-1 and operand and stop-y <= .2*max(b[3]-b[1] for b, _, _ in glyphs):
            if y > glyphs[i-1][0][1] + .55*(glyphs[i-1][0][3]-glyphs[i-1][0][1]):
                parts.append("." if end-x >= .8*(stop-y) else ",")
                continue
        if score < .94:
            return None
        scores.append(score)
        value = tex(char)
        run = run+1 if char.isalpha() else 0
        if run > 2:
            return None
        if char == "(":
            depth += 1
            operand = False
        elif char == ")":
            if not operand or depth == 0:
                return None
            depth -= 1
        elif char.startswith("-") and len(char) == 2:
            if not operand:
                return None
            value = "^{" + char + "}"
            connected = True
        elif char in "+-=♯±∓" or char in RELATION:
            if not operand:
                return None
            connected = True
            operand = False
        elif char in "∂∇":
            # A differential needs its own argument on the right.
            operand = False
        elif char.isalnum() or char in "∅∞":
            if operand and glyphs[i-1][1].isalpha():
                (_, t, right, bottom), _, _ = glyphs[i-1]
                h = bottom-t
                if stop-y < .82*h and x-right <= .3*h:
                    if y >= t+.35*h and stop >= bottom+.06*h:
                        value = "_{" + value + "}"
                    elif stop <= t+.72*h and y <= t:
                        value = "^{" + value + "}"
                    elif char.isdigit():
                        return None
            operand = True
        else:
            return None
        parts.append(value)
    if depth or not operand or not connected:
        return None
    return _join(parts), min(scores)
