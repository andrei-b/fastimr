"""Supplemental inline CTC vocabulary for scanned text."""
from collections import defaultdict
import re
import string

from . import _engine, _expression as expr, _line, _scientific as sci

_SCRIPTS = tuple(role + "{" + c + "}" for role in "_^" for c in string.ascii_letters)
SYMBOLS = expr.SYMBOLS + tuple(t for t in _SCRIPTS if t not in expr.INDEX)
_SCRIPT = r"[_^]\{[a-zA-Z0-9]\}"
_CALL = re.compile(r"(?:[a-zA-Z]{1,2}|[a-zA-Z]" + _SCRIPT + r")\([a-zA-Z0-9](?:" + _SCRIPT + r")?\)[.,]?")


def decode(logits, *, fragment=False):
    ids, peaks = _line.collapse(logits)
    tokens = [SYMBOLS[i] for i in ids]
    text = sci.latex(tokens)
    return text, float(min(peaks, default=0)), expr.valid(tokens)


def select(views, *, scripts=False):
    """Require agreement on a full reading, including the argument and any index."""
    votes = defaultdict(list)
    for text, confidence, structured in views:
        if confidence < .80:
            continue
        if (structured or _CALL.fullmatch(text) or expr._COMPACT.fullmatch(text)
                or (scripts and _engine.PAIR_TEXT.fullmatch(text))):
            votes[text].append(confidence)
    for text, scores in votes.items():
        scores.sort(reverse=True)
        if len(scores) >= 3 and scores[0] >= .92 and scores[1] >= .85:
            return text, scores[2]
    return None


class ScanReader:
    def __init__(self, path):
        self.model = _line.LineReader(path, symbols=SYMBOLS)

    def read(self, groups, *, scripts=False):
        readings = iter(self.model.read([view for group in groups for view in group], decoder=decode))
        return [select([next(readings) for _ in group], scripts=scripts) for group in groups]
