"""Vocabulary shared by the scientific equation reader and its synthetic corpus."""
import re
import string

from . import _line

BINARY = (r"\wedge", r"\vee", r"\ltimes", r"\rtimes", r"\otimes", r"\oplus",
          r"\cap", r"\cup", r"\cdot", r"\pm", r"\star", r"\circ")
RELATIONS = (r"\cong", r"\simeq", r"\approx", r"\equiv", r"\in", r"\subset",
             r"\subseteq", r"\rightarrow", r"\longrightarrow", r"\Rightarrow",
             r"\mapsto", r"\leftrightarrow")
ARROWS = tuple(r"\stackrel{" + x + r"}{\longrightarrow}" for x in
               (r"\pi", r"\alpha", r"\beta", r"\gamma", "f", "g", "i", "p"))
CALLIGRAPHIC = tuple(r"\mathcal{" + c + "}" for c in string.ascii_uppercase)
GREEK = tuple("\\" + x for x in "eta zeta xi rho tau nu kappa psi chi epsilon Gamma Sigma Phi Lambda".split())
PRIMES = ("'", "''")
INDICES = tuple("_{" + x + "}" for x in ("c", "a", "b", "x", "y", "V", "W", "U", "V'", "W'", "V''",
                                        "i,j", "i+1", "n+1", "V,V'", "V',V''", "V,V''", "U,U'"))
SYMBOLS = (_line.SYMBOLS + BINARY + RELATIONS + ARROWS + CALLIGRAPHIC + GREEK +
           PRIMES + INDICES + ("[", "]", ",", ".", r"\infty", r"\partial", r"\nabla"))
INDEX = {token: i for i, token in enumerate(SYMBOLS)}


def latex(tokens):
    parts = []
    for token in tokens:
        if parts and re.fullmatch(r"\\[a-zA-Z]+", parts[-1]) and token[0] in string.ascii_letters:
            parts.append(" ")
        if token in _line.COMMANDS:
            token = "\\" + _line.COMMANDS[token]
        parts.append(token)
    return "".join(parts)


WIDTH = _line.WIDTH


def prepare(image, height=26):
    return _line.prepare(image, height, max_width=WIDTH)


def decode(logits, *, fragment=False):
    ids, peaks = _line.collapse(logits)
    if not ids:
        return None
    tokens = [SYMBOLS[i] for i in ids]
    relations = RELATIONS + ARROWS + ("=", "<", ">", "≤", "≥", "≠")
    if not any(t in relations for t in tokens[1:-1]):
        return None
    operators = BINARY + relations + ("+", "-", "×", ",")
    stack = []
    operand = False
    for i, t in enumerate(tokens):
        if t in ("(", "["):
            stack.append(")" if t == "(" else "]")
            operand = False
        elif t in (")", "]"):
            if not operand or not stack or stack.pop() != t:
                return None
        elif t in PRIMES or t.startswith(("_", "^")):
            if not operand and not (i and tokens[i-1] == "×" and t == "_{c}"):
                return None
            if i and (tokens[i-1] in PRIMES or tokens[i-1].startswith(("_", "^"))):
                return None
        elif t in (",", ".") and i == len(tokens)-1:
            break
        elif t in operators:
            if not operand and t not in ("+", "-"):
                return None
            operand = False
        else:
            operand = True
    # A single dubious operator matters even on a very long line.
    confidence = float(min(peaks))
    if stack or not operand or confidence < .70:
        return None
    return latex(tokens), confidence


class ScientificReader:
    def __init__(self, path):
        self.model = _line.LineReader(path, symbols=SYMBOLS)

    def read(self, images):
        return self.model.read(images, decoder=decode)
