"""Printed, single-line expressions embedded in prose."""
from collections import defaultdict
import re
import string
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps

from . import _alphabet, _engine, _indices, _letters, _line, _scientific as sci

BLACKBOARD = tuple(r"\mathbb{" + c + "}" for c in string.ascii_uppercase)
LOWER = tuple("_{" + c + "}" for c in sci.CALLIGRAPHIC)
EXTRA = ("/", ":", ";", r"\sim", r"^{\infty}", r"_{\ast}", r"^{\ast}")
SYMBOLS = sci.SYMBOLS + BLACKBOARD + LOWER + EXTRA
INDEX = {t: i for i, t in enumerate(SYMBOLS)}
RELATIONS = sci.RELATIONS + sci.ARROWS + ("=", "<", ">", "≤", "≥", "≠", r"\sim")
OPERATORS = sci.BINARY + ("+", "-", "×", "/")


def valid(tokens):
    """Require a complete relation or product, keeping pure scripts with the pair reader."""
    if tokens and tokens[-1] in (".", ",", ":", ";"):
        tokens = tokens[:-1]
    if not tokens:
        return False
    stack, operand, structure = [], False, False
    letters = 0
    for i, token in enumerate(tokens):
        previous = tokens[i-1] if i else ""
        letters = letters + 1 if token in string.ascii_letters else 0
        if letters > 3 or token in (".", ";"):
            return False
        if token in ("(", "["):
            stack.append(")" if token == "(" else "]")
            operand = False
        elif token in (")", "]"):
            if not operand or not stack or stack.pop() != token:
                return False
            operand = True
        elif token.startswith(("_", "^")) or token in sci.PRIMES:
            if previous in OPERATORS and token in LOWER + ("_{c}",):
                # An indexed operation can itself be the symbol in prose.
                if i == len(tokens)-1 and token in LOWER:
                    return not stack
                continue
            if token in LOWER:
                return False
            if not operand or previous.startswith(("_", "^")) or previous in sci.PRIMES:
                return False
        elif token in RELATIONS or token in OPERATORS or token in (":", ","):
            if not operand:
                if i == 0 and token in OPERATORS and len(tokens) == 2 and tokens[1] in LOWER:
                    continue
                if token not in ("+", "-"):
                    return False
            elif token not in (":", ","):
                structure = True
            operand = False
        else:
            operand = True
    return operand and not stack and structure


# Simple calls and decorated letters lack the binary operator required
# by valid(). Keep the grammar narrow so that prose and ordinary script
# pairs still go to their original readers.
_LETTER = r"(?:[a-zA-Z]|\\[a-zA-Z]+)"
_MARK = r"(?:'|[\^_]\{\\ast\}|\^\{-[0-9]\})"
_DECORATED = re.compile(_LETTER + _MARK + r"[.,]?")
_ARG = _LETTER + r"(?:" + _MARK + r"|[\^_]\{[0-9ijkmn]\})?"
_COMPACT = re.compile(_LETTER + "(?:" + _MARK + r"|\(" + _ARG + "(?:," + _ARG + r")?\))[.,]?")
_PAIR = re.compile(r"\(" + _ARG + "," + _ARG + r"\)[.,]?")


def decode(logits, *, fragment=False):
    ids, peaks = _line.collapse(logits)
    tokens = [SYMBOLS[i] for i in ids]
    return sci.latex(tokens), float(min(peaks, default=0)), valid(tokens)


def clean_edges(image):
    """Remove a single clipped row from another line, only across a clear gutter."""
    gray = ImageOps.autocontrast(image.convert("L"))
    mask = np.asarray(gray) < 190
    h, w = mask.shape
    if h < 12 or w < 2 * h:
        return image
    occupied = mask.any(axis=1)
    gap = max(3, h // 6)
    top = occupied[0] and not occupied[1:gap+1].any()
    bottom = occupied[-1] and not occupied[-gap-1:-1].any()
    if not top and not bottom:
        return image
    return image.crop((0, int(top), w, h-int(bottom)))


def prepare_expression(image):
    # Keep an owned copy for splitting pairs after the source file is closed.
    gray = clean_edges(image.convert("L"))
    views = [pixels for h in (20, 22, 24, 26, 28) if (pixels := sci.prepare(gray, h)) is not None]
    return (gray, views) if views else None


def consensus(answers):
    """Keep operator readings first and require three strong votes for compact notation."""
    votes = defaultdict(list)
    compact = defaultdict(list)
    for text, confidence, structured in answers:
        if structured and confidence >= .55:
            votes[text].append(confidence)
        elif confidence >= .80 and (_COMPACT.fullmatch(text) or _PAIR.fullmatch(text)):
            compact[text].append(confidence)
    accepted = [(text, sorted(scores, reverse=True)[1])
                for text, scores in votes.items()
                if len(scores) >= 2 and max(scores) >= .80]
    if accepted:
        return accepted[0] if len(accepted) == 1 else None
    for text, scores in compact.items():
        if len(scores) >= 3 and max(scores) >= .90:
            return text, sorted(scores, reverse=True)[2]
    return None


def pair_crops(image, answers):
    """Use the line model for punctuation and isolated ink for the two scripts."""
    endings = [s for s in ("", ",", ".")
               if sum(t.startswith("(") and t.endswith(")" + s) and t.count(",") == 1 + (s == ",")
                      for t, _, _ in answers) >= 3]
    if not endings:
        return None
    suffix = endings[0]
    ink = np.asarray(ImageOps.autocontrast(image)) < 190
    runs = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False])).reshape(-1, 2)
    if suffix:
        runs = runs[:-1]
    if not 5 <= len(runs) <= 7:
        return None
    occupied = np.flatnonzero(ink.any(axis=1))
    ink = ink[occupied[0]:occupied[-1]+1]
    h = len(ink)

    # Require two tall delimiters and a single low, detached separator.
    def rows(run):
        return np.flatnonzero(ink[:, run[0]:run[1]].any(axis=1))

    for edge in (runs[0], runs[-1]):
        ys = rows(edge)
        if ys[-1]-ys[0] < .65*h or edge[1]-edge[0] > .35*h:
            return None
    separators = [i for i in range(2, len(runs)-2)
                  if rows(runs[i])[0] > .52*h and runs[i, 1]-runs[i, 0] < .20*h]
    if len(separators) != 1:
        return None
    i = separators[0]
    # The script model cannot represent accents. A detached upper band
    # over either operand can be a tilde, which it would silently drop.
    for left, right in ((1, i-1), (i+1, len(runs)-2)):
        ys = rows((runs[left, 0], runs[right, 1]))
        if (np.diff(ys) > 1).any():
            return None
    halves = [image.crop((int(a), 0, int(b), image.height))
              for a, b in ((runs[1, 0], runs[i-1, 1]), (runs[i+1, 0], runs[-2, 1]))]
    try:
        return [_engine.prepare(im) for im in halves], suffix
    except ValueError:
        return None


def _group_crop(image, candidates):
    """Find a full pair of parentheses and independently confirm punctuation."""
    if image is None or len(candidates) < 3:
        return None
    texts = [t for t, _, _ in candidates if t.rstrip(".,").endswith(")")]
    if (sum(t.startswith("(") for t in texts) < 2
            or sum(bool(re.search(r"[<>/+=-]", t)) for t in texts) < 3):
        return None
    ink = _alphabet._ink(image)
    if ink is None:
        return None
    parts = _engine.separate_glyphs(ink[None] / 255, 65)
    if len(parts) < 4:
        return None
    left = parts[0][0]
    right = parts[-2 if parts[-1][0][3] < .45*len(ink) else -1][0]
    if left[0] > 1 or not _alphabet.parentheses(ink, left, right):
        return None
    x, y, w, h = right
    rows, cols = np.nonzero(ink[:, x+w:] > 65)
    suffix = ""
    if len(cols):
        if (rows.min() < y+.50*h or rows.max()-rows.min() > .45*h
                or cols.max() > .50*h or cols.max()-cols.min() > .32*h):
            return None
        tall = np.ptp(rows)+1 > max(.25*h, 1.2*(np.ptp(cols)+1))
        suffix = "," if tall else "."
    if sum(t.endswith(")"+suffix) for t in texts) < 3:
        return None
    start = left[0] + left[2]
    if x-start < .8*h:
        return None
    return Image.fromarray(255-ink[:, start:x]), suffix


class ExpressionReader:
    def __init__(self, path, script=None):
        from ._special import SpecialReader

        self.special = SpecialReader(path.parent)
        self.model = _line.LineReader(path, symbols=SYMBOLS)
        self.scan_path = path.with_name("inline-scan.onnx")
        self.scan = None
        self.wide_path = path.with_name("wide.onnx")
        self.wide = None
        self.script = script
        self.script_path = path.with_name("inline-book-paired.onnx")

    def _retry_mark(self, image, candidates):
        # A tiny star or prime can disappear at an even resampling height.
        # Require repeated evidence before retrying and a fresh consensus.
        marks = [t for t, score, _ in candidates if score >= .55 and _DECORATED.fullmatch(t)]
        if len(marks) < 2:
            return None
        views = [sci.prepare(image, h) for h in (21, 23, 25, 27, 29)]
        retry = consensus(self.model.read([v for v in views if v is not None], decoder=decode))
        return retry if retry and marks.count(retry[0]) >= 2 else None

    def _retry_group(self, image, candidates):
        crop = _group_crop(image, candidates)
        if not crop:
            return None
        inner, suffix = crop
        # Decode the interior once, without recursion or the scan fallback.
        # Require the same operator in the full-span readings.
        group = prepare_expression(inner)
        if not group:
            return None
        answer = consensus(self.model.read(group[1], decoder=decode))
        if not answer or answer[1] < .80:
            return None
        text, confidence = answer
        simple = re.fullmatch(r"[a-zA-Z0-9]([<>/+=-])[a-zA-Z0-9](?:[_^]\{[a-zA-Z0-9]\})?", text)
        if not simple or sum(simple[1] in t for t, _, _ in candidates) < 3:
            return None
        return "(" + text + ")" + suffix, confidence

    def _wide_algebra(self, group, candidates):
        # The algebra vocabulary lacks arrows and indexed operators. Require
        # evidence of an ordinary relation before consulting this model.
        if (len(group) < 3 or group[-1].shape[-1] <= _line.SHORT_WIDTH
                or sum("=" in t for t, _, _ in candidates) < 2
                or _line.has_long_bar(group[-1])):
            return None
        if self.wide is None:
            self.wide = _line.LineReader(self.wide_path)
        votes = defaultdict(list)
        for reading in self.wide.read(group[-3:]):
            if reading and reading[1] >= .98 and "=" in reading[0]:
                votes[reading[0]].append(reading[1])
        for text, scores in votes.items():
            if len(scores) >= 2:
                return text, min(scores)
        return None

    def retry_scans(self, groups, missing, *, scripts=False):
        # Only retry complete short spans, never the centre crop used for gating.
        pending = {i: groups[i][1] for i in missing
                   if len(groups[i][1]) == 5 and groups[i][1][-1].shape[-1] <= 640}
        if not pending:
            return
        if self.scan is None:
            from ._scan import ScanReader

            self.scan = ScanReader(self.scan_path)
        answers = self.scan.read(pending.values(), scripts=scripts)
        for i, answer in zip(pending, answers, strict=True):
            if answer:
                yield i, answer

    def read(self, groups, *, retry=True):
        results = []
        answers = iter(self.model.read([v for _, group in groups for v in group], decoder=decode))
        for image, group in groups:
            candidates = [next(answers) for _ in group]
            answer = (consensus(candidates) or self._wide_algebra(group, candidates)
                      or self._retry_mark(image, candidates) or self._retry_group(image, candidates))
            if (not answer or _PAIR.fullmatch(answer[0])) and (pair := pair_crops(image, candidates)):
                pixels, suffix = pair
                if self.script is None:
                    self.script = _engine.Reader(self.script_path)
                parts = self.script.read(pixels)
                best = [p["readings"][0] for p in parts if p["math"] >= .95 and p["readings"]]
                if len(best) == 2 and all(_engine.PAIR_TEXT.fullmatch(r["text"]) for r in best):
                    confidence = min(r["confidence"] for r in best)
                    if confidence >= .90:
                        answer = ("(" + ",".join(r["text"] for r in best) + ")" + suffix, confidence)
                    elif answer:
                        # One clear isolated script can contradict a line
                        # reading even when the other half is uncertain.
                        operands = answer[0].rstrip(".,")[1:-1].split(",")
                        if any(r["confidence"] >= .95 and r["text"].replace(" ", "") != token
                               for r, token in zip(best, operands, strict=True)):
                            answer = None
            results.append(self.special.read(image, answer))
        if retry:
            missing = (i for i, answer in enumerate(results) if answer is None)
            for i, answer in self.retry_scans(groups, missing):
                results[i] = answer
        return results


class InlineInput(NamedTuple):
    pixels: np.ndarray
    expression: tuple
    extended: bool
    gate_only: bool


def prepare_inline(image):
    expression = prepare_expression(image)
    if expression is None:
        return None
    gate_only = False
    try:
        compact = _engine.prepare(image)
    except ValueError:
        # A long expression can exceed the script model's width. Use the
        # centre only to check for math, never as a reading of the full line.
        gray = ImageOps.autocontrast(expression[0])
        bounds = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
        if not bounds:
            return None
        ink = gray.crop(bounds)
        middle, radius = ink.width // 2, 2 * ink.height
        try:
            compact = _engine.prepare(ink.crop((middle-radius, 0, middle+radius, ink.height)))
        except ValueError:
            return None
        gate_only = True
    columns = np.flatnonzero((compact[0] > .25).any(axis=0))
    extended = len(columns) and columns[-1] - columns[0] >= 48
    return InlineInput(compact, expression, extended, gate_only)


class InlineReader:
    def __init__(self, models):
        self.verifier = _alphabet.InlineVerifier()
        self.script = _engine.Reader(models / "inline-book-paired.onnx")
        self.expression = ExpressionReader(models / "expression.onnx", self.script)

    def _pitch_score(self, gray, pitches):
        """Return the weaker of the two best math scores at distinct sizes."""
        views = [prepare_inline(gray.resize((round(gray.width*h/gray.height), h),
                                            Image.Resampling.BILINEAR)) for h in pitches]
        if not all(views):
            return 0.
        results = self.script.read([view.pixels for view in views])
        return sorted(answer["math"] for answer in results)[-2]

    def _retry_differential(self, item, result, book):
        """Give a book-supported differential the same two-view math check."""
        image = item.expression[0]
        if (image is None or result["math"] < .50 or image.height < 30
                or not .70*image.height <= image.width <= 2.5*image.height):
            return
        match = book.recognize(image)
        if not match or match[1] < .96:
            return
        text, confidence = match
        if not re.fullmatch(r"(?:d|\\(?:partial|Delta|nabla)\s*)(?:[A-Za-z]|\\[a-zA-Z]+)[.,;]?", text):
            return
        score = self._pitch_score(ImageOps.autocontrast(image), (12, 16, 24, 36))
        if score >= _engine.MATH_THRESHOLD:
            result.update(math=score, readings=[{"text": text, "confidence": confidence}])

    def _retry_print(self, item, result, book=None):
        # Grey paper and white page masks can depress the script model's
        # math score. Retry the *gate* only for complete, structured print,
        # and require both binarizations to pass it independently.
        image = item.expression[0]
        if image is None:
            return
        weak = result["math"] < .02 or (image.width < 1.3*image.height
                                       and (image.width < .70*image.height or result["math"] < .20))
        if weak and not (.56*image.height <= image.width <= 1.75*image.height and image.height >= 15):
            return
        printed = self.verifier.printed(image, gated=True)
        pair = False
        if (book is not None and not weak and result["math"] >= .25 and image.height >= 15
                and .7*image.height <= image.width <= 2*image.height
                and (not printed or printed[1] < .975)):
            # Small Greek bases can resemble Latin text. Require the
            # actual book, the independent print reader at a different
            # size and both math gates before admitting a simple index.
            from . import _notation

            match = book.recognize(image)
            if (match and match[1] >= .93 and match[0].split("_", 1)[0] in _notation.GREEK
                    and re.fullmatch(r"\\[a-zA-Z]+_\{[a-zA-Z0-9]\}[.,;]?", match[0])):
                h = 24 if image.height < 21 or image.height >= 30 else 36
                if self.verifier._confirm(image, match[0], scale=h/image.height) >= .93:
                    printed, pair = match, True
        if not printed or printed[1] < .90:
            return
        text, confidence = printed
        # A partial derivative can resemble two letters of running text.
        # In this narrow grammar printed() has independently verified the
        # sign and the same complete expression at two different scales.
        if _alphabet._CALCULUS.fullmatch(text) and confidence >= .96:
            result.update(math=confidence, readings=[{"text": text, "confidence": confidence}])
            return
        if weak:
            return
        compact = (confidence >= .975 and result["math"] >= .25 and
                   ("_" in text or "^" in text or r"\infty" in text
                    or re.fullmatch(r"[a-zA-Z][+<>=]\d{1,2}[.,;]?", text)))
        if not (compact or pair or text.startswith("‘") and text.endswith("’")
                or text.count("_") + text.count("^") >= 2 or "(" in text or "!" in text
                or r"\operatorname{" in text or (r"\{" in text and r"\}" in text)
                or text.count(",") >= 2 or text.count("\\") >= 3):
            return
        gray = ImageOps.autocontrast(image)
        inputs = []
        # Closely spaced indices in wide lists can bleed together.
        # Test the darker interior of each stroke for these spans.
        dense = (image.width >= 6*image.height and text.count("_") >= 3 and confidence >= .97)
        for threshold in ((55, 80) if dense else (65, 105)):
            view = prepare_inline(gray.point(lambda v: 255 if v > threshold else 0))
            if view is None:
                return
            inputs.append(view.pixels)
        # On native bilevel pages the two threshold images are identical.
        # Test independent lower pitches for high-confidence structured math.
        scores = [answer["math"] for answer in self.script.read(inputs)]
        score = min(scores)
        if (score < _engine.MATH_THRESHOLD and image.height >= 30 and confidence >= .96
                and result["math"] >= .50):
            pitches = (12, 16, 24, 36) if compact else (16, 24)
            score = self._pitch_score(gray, pitches)
        if score >= _engine.MATH_THRESHOLD:
            result.update(math=score, readings=[{"text": text, "confidence": confidence}])

    def read(self, batch, *, book=None):
        scripts = self.script.read([item.pixels for item in batch])
        candidates = [item.expression if result["math"] >= _engine.MATH_THRESHOLD else (None, [])
                      for item, result in zip(batch, scripts, strict=True)]
        expressions = self.expression.read(candidates, retry=False)
        for result, item, expression in zip(scripts, batch, expressions, strict=True):
            if item.gate_only:
                result["readings"] = []
            # An indexed operator can be as narrow as a single script pair.
            if expression and not (item.extended or item.gate_only):
                text = expression[0]
                if not _COMPACT.fullmatch(text) and r"_{\mathcal{" not in text:
                    continue
            if not expression:
                if item.extended and result["readings"]:
                    top = result["readings"][0]
                    text = top["text"]
                    # Never replace a long span with a low-confidence fragment.
                    if (text.count("(") != text.count(")") or text.count("[") != text.count("]")
                            or (top["confidence"] < .80 and not _engine.PAIR_TEXT.fullmatch(text))):
                        # Give a split index one chance to explain the entire
                        # span before discarding a low-confidence fragment.
                        checked = None
                        if result["math"] >= .98 and (_indices.CANDIDATE.fullmatch(text)
                                                       or _letters.script_candidate(text)
                                                       or _letters.CALL.fullmatch(text)):
                            checked = self.verifier.check(item.expression[0], text, top["confidence"])
                        if checked:
                            result["readings"] = [{"text": checked[0], "confidence": checked[1]},
                                                  *(r for r in result["readings"] if r["text"] != checked[0])]
                        else:
                            result["readings"] = []
                continue
            latex, confidence = expression
            others = [r for r in result["readings"] if r["text"] != latex]
            result["readings"] = [{"text": latex, "confidence": confidence}, *others]
        # A further pass can fill abstentions while leaving accepted script
        # and expression predictions and their alternative rankings intact.
        missing = (i for i, r in enumerate(scripts) if not r["readings"])
        for i, (text, confidence) in self.expression.retry_scans(candidates, missing, scripts=True):
            scripts[i]["readings"] = [{"text": text, "confidence": confidence}]
        for item, result in zip(batch, scripts, strict=True):
            readings = result["readings"]
            if result["math"] >= _engine.MATH_THRESHOLD:
                current = readings[0]["text"] if readings else ""
                recovered = self.verifier.recover(item.expression[0], current)
                if recovered and recovered[0] != current:
                    text, confidence = recovered
                    result["readings"] = [{"text": text, "confidence": confidence},
                                          *(r for r in readings if r["text"] != text)]
                    continue
            if result["math"] < .98 or not readings:
                continue
            best = readings[0]
            checked = self.verifier.check(item.expression[0], best["text"], best["confidence"],
                                          [r["text"] for r in readings[1:]])
            if checked:
                text, confidence = checked
                result["readings"] = [{"text": text, "confidence": confidence},
                                      *(r for r in readings if r["text"] != text)]
        for item, result in zip(batch, scripts, strict=True):
            if result["math"] < _engine.MATH_THRESHOLD:
                self._retry_print(item, result, book)
                if book is None:
                    continue
                if result["math"] < _engine.MATH_THRESHOLD:
                    self._retry_differential(item, result, book)
                    continue
            readings = result["readings"]
            if book is not None and (match := book.recognize(item.expression[0])):
                text, confidence = match
                result["readings"] = [{"text": text, "confidence": confidence},
                                      *(r for r in readings if r["text"] != text)]
                continue
            current = readings[0]["text"] if readings else ""
            # The script and expression decoders can both be confident
            # about different readings. Keep a strong runner-up available
            # for independent verification against the segmented print.
            alternatives = [r["text"] for r in readings[1:]
                            if readings[0]["confidence"] < .80 or r["confidence"] >= .78]
            printed = self.verifier.printed(item.expression[0], current, gated=True,
                                            alternatives=alternatives,
                                            original_confidence=readings[0]["confidence"] if readings else 1.)
            if printed:
                text, confidence = printed
                result["readings"] = [{"text": text, "confidence": confidence},
                                      *(r for r in readings if r["text"] != text)]
        return scripts
