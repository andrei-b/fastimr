"""Normalization and CTC vocabulary for single-line display equations."""

from dataclasses import dataclass
import string

import numpy as np
from PIL import Image, ImageOps

from ._engine import COMMANDS, probabilities

GLYPHS = string.ascii_letters + string.digits + "+-=()<>≤≥≠×αβγδθλμπσφωΔΩ"
SCRIPTS = string.digits + "ijkmn"
SYMBOLS = ("", *GLYPHS, *(s + "{" + c + "}" for s in "_^" for c in SCRIPTS))
HEIGHT = 32
SHORT_WIDTH = 384
WIDTH = 3072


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


def equation_ink(gray):
    """Exclude a detached sentence stop from an equation-only crop."""
    box = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not box:
        return gray
    ink = gray.crop(box)
    w, h = ink.size
    if w < 2*h or h < 14:
        return ink
    # A prime sits high. A script is usually taller. Require a clear gap and
    # a single compact mark in the lower right, away from surrounding ink.
    mask = np.asarray(ink) < 190
    gaps = np.flatnonzero(~mask.any(axis=0))
    if not len(gaps):
        return ink
    start = int(gaps[-1]) + 1
    if w-start > .22*h:
        return ink
    ys = np.flatnonzero(mask[:, start:].any(axis=1))
    height = ys[-1]-ys[0]+1
    if (ys[0] >= .6*h and height <= .4*h and not (np.diff(ys) > 1).any()
            and (height <= .23*h or (w-start <= .18*h and height >= 1.5*(w-start)))):
        return ink.crop((0, 0, start, h))
    return ink


def has_long_bar(pixels):
    """The algebra head can mistake arrow shafts or fraction bars for minus signs."""
    mask = pixels[0] > .24
    _, edges = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    height = mask.any(axis=1).sum()
    return bool(len(edges) and (edges[1::2] - edges[::2]).max() > 1.15 * height)


@dataclass
class Crop:
    """Keep the original masked ink for independent resampling."""
    ink: Image.Image
    pixels: np.ndarray

    @classmethod
    def make(cls, ink, height=26):
        pixels = prepare(ink, height)
        return cls(ink, pixels) if pixels is not None else None


def prepare_equation(image):
    ink = equation_ink(ImageOps.autocontrast(image.convert("L")))
    return Crop.make(ink, 28 if 26 * ink.width > (SHORT_WIDTH - 8) * ink.height else 26)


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
    return validate(*collapse(logits), fragment=fragment)


def validate(ids, peaks, *, fragment):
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
        for width, indices in groups.items():
            # Bound feature-map memory even for five views of 32 wide crops.
            limit = max(1, 32 * SHORT_WIDTH // width)
            for start in range(0, len(indices), limit):
                chunk = indices[start:start+limit]
                batch = np.stack([images[i] for i in chunk])
                logits, = self.session.run(["logits"], {"image": batch})
                for i, row in zip(chunk, logits, strict=True):
                    results[i] = decoder(row, fragment=fragment)
        return results


class EquationReader:
    """Keep the original weights for short equations and load the wide model on demand."""

    def __init__(self, models):
        from ._special import SpecialReader

        self.special = SpecialReader(models)
        self.short = LineReader(models / "line.onnx")
        self.wide_path = models / "wide.onnx"
        self.wide = None
        self.selector = None

    def read(self, crops):
        images = [crop.pixels for crop in crops]
        results = [None] * len(images)
        for wide in (False, True):
            indices = [i for i, im in enumerate(images) if (im.shape[-1] > SHORT_WIDTH) == wide]
            if wide:
                indices = [i for i in indices if not has_long_bar(images[i])]
            if not indices:
                continue
            if wide:
                from . import _selector

                if self.wide is None:
                    self.wide = LineReader(self.wide_path)
                    self.selector = _selector.Selector(self.wide_path.with_name("wide-selector.json"))
                groups = _selector.candidates(self.wide, [crops[i] for i in indices])
                answers = [self.selector.choose(group) for group in groups]
            else:
                answers = self.short.read([images[i] for i in indices])
            for i, answer in zip(indices, answers, strict=True):
                results[i] = answer
        return [self.special.read(crop.ink, answer) for crop, answer in zip(crops, results, strict=True)]
