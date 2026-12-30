"""Normalization and CTC vocabulary for single-line display equations."""

import string

import numpy as np
from PIL import Image, ImageOps

from ._engine import COMMANDS, probabilities

GLYPHS = string.ascii_letters + string.digits + "+-=()<>≤≥≠×αβγδθλμπσφωΔΩ"
SCRIPTS = string.digits + "ijkmn"
SYMBOLS = ("", *GLYPHS, *(s + "{" + c + "}" for s in "_^" for c in SCRIPTS))
HEIGHT = 32
WIDTH = 384


def prepare(image, height=26, *, max_width=WIDTH):
    gray = ImageOps.autocontrast(image.convert("L"))
    bounds = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not bounds or gray.getextrema()[0] == gray.getextrema()[1]:
        return None
    ink = gray.crop(bounds)
    scale = min(height / ink.height, (max_width - 8) / ink.width)
    h, w = round(ink.height * scale), round(ink.width * scale)
    if h < 12 or w < 1:
        return None
    width = ((w + 8 + 63) // 64) * 64
    pixels = np.zeros((1, HEIGHT, width), dtype=np.float32)
    y = (HEIGHT - h) // 2
    pixels[0, y:y+h, 4:4+w] = 1 - np.asarray(ink.resize((w, h), Image.Resampling.BILINEAR)) / 255
    return pixels


def latex(ids):
    return "".join("\\" + COMMANDS[c] + " " if c in COMMANDS else c
                   for c in (SYMBOLS[i] for i in ids)).strip()


def collapse(logits):
    """Return one symbol and peak probability per nonblank CTC run."""
    scores = probabilities(logits)
    path = scores.argmax(axis=1)
    ids, peaks = [], []
    for t, value in enumerate(path):
        if not value:
            continue
        if t and value == path[t-1]:
            peaks[-1] = max(peaks[-1], scores[t, value])
        else:
            ids.append(value)
            peaks.append(scores[t, value])
    return ids, peaks


def decode(logits, *, fragment=False):
    """Collapse CTC runs and discard incomplete or low-confidence lines."""
    ids, peaks = collapse(logits)
    if not ids:
        return None
    confidence = float(np.exp(np.log(peaks).mean()))
    parts = [SYMBOLS[i] for i in ids]
    operators = "+-×=<>≤≥≠"
    if confidence < .80 or (not fragment and not any(c in operators for c in parts[1:-1])):
        return None
    depth = 0
    operand = False
    for i, part in enumerate(parts):
        if part == "(":
            depth += 1
            operand = False
        elif part == ")":
            if not operand or not depth:
                return None
            depth -= 1
        elif part in operators:
            if not operand and part not in "+-" and not (fragment and i == 0):
                return None
            operand = False
        elif part.startswith(("_", "^")):
            if not operand or parts[i-1].startswith(("_", "^")):
                return None
        else:
            operand = True
    if depth or (not fragment and not operand):
        return None
    return latex(ids), confidence


class LineReader:
    def __init__(self, path, *, symbols=SYMBOLS):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if self.session.get_modelmeta().custom_metadata_map.get("symbols") != " ".join(symbols):
            raise ValueError("Incompatible FastIMR line vocabulary")

    def read(self, images, *, fragment=False, decoder=decode):
        # A bidirectional LSTM sees right padding. Keep padding independent
        # of neighboring images by batching only identical width buckets.
        groups = {}
        for i, image in enumerate(images):
            groups.setdefault(image.shape[-1], []).append(i)
        results = [None] * len(images)
        for indices in groups.values():
            batch = np.stack([images[i] for i in indices])
            logits, = self.session.run(["logits"], {"image": batch})
            for i, row in zip(indices, logits, strict=True):
                results[i] = decoder(row, fragment=fragment)
        return results
