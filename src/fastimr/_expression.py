"""Printed, single-line expressions embedded in prose."""
from collections import defaultdict
import string

import numpy as np
from PIL import ImageOps

from . import _engine, _line, _scientific as sci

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


def decode(logits, *, fragment=False):
    ids, peaks = _line.collapse(logits)
    tokens = [SYMBOLS[i] for i in ids]
    if not peaks or min(peaks) < .55 or not valid(tokens):
        return None
    return sci.latex(tokens), float(min(peaks))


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


def views(image):
    image = clean_edges(image)
    return [pixels for h in (20, 22, 24, 26, 28) if (pixels := sci.prepare(image, h)) is not None]


class ExpressionReader:
    def __init__(self, path):
        self.model = _line.LineReader(path, symbols=SYMBOLS)

    def read(self, groups):
        # A weak glyph can turn an arrow into a minus sign. Require agreement
        # across normalizations and score the weakest token in each reading.
        results = []
        answers = iter(self.model.read([v for group in groups for v in group], decoder=decode))
        for group in groups:
            votes = defaultdict(list)
            for _ in group:
                answer = next(answers)
                if answer:
                    text, confidence = answer
                    votes[text].append(confidence)
            accepted = [(text, sorted(scores, reverse=True)[1])
                        for text, scores in votes.items()
                        if len(scores) >= 2 and max(scores) >= .80]
            results.append(accepted[0] if len(accepted) == 1 else None)
        return results


def prepare_inline(image):
    try:
        compact = _engine.prepare(image)
    except ValueError:
        return None
    # Short bases and their indices retain the calibrated script reader.
    columns = np.flatnonzero((compact[0] > .25).any(axis=0))
    extended = len(columns) and columns[-1] - columns[0] >= 48
    return compact, views(image) if extended else []


class InlineReader:
    def __init__(self, models):
        self.script = _engine.Reader(models / "inline-book-paired.onnx")
        self.expression = ExpressionReader(models / "expression.onnx")

    def read(self, batch):
        scripts = self.script.read([pixels for pixels, _ in batch])
        candidates = [images if result["math"] >= _engine.MATH_THRESHOLD else []
                      for (_, images), result in zip(batch, scripts, strict=True)]
        for result, images, expression in zip(scripts, candidates, self.expression.read(candidates), strict=True):
            if not expression:
                if images and result["readings"]:
                    top = result["readings"][0]
                    text = top["text"]
                    # Never replace a long span with a low-confidence fragment.
                    if (text.count("(") != text.count(")") or text.count("[") != text.count("]")
                            or (top["confidence"] < .80 and not _engine.PAIR_TEXT.fullmatch(text))):
                        result["readings"] = []
                continue
            latex, confidence = expression
            others = [r for r in result["readings"] if r["text"] != latex]
            result["readings"] = [{"text": latex, "confidence": confidence}, *others]
        return scripts
