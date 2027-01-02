"""Verify closely resembling letterforms and non-mathematical signs."""
from pathlib import Path

import numpy as np

from . import _engine, _spatial

LABELS = "xXχ×𝐱𝒙𝛘yY𝒴∈ϵε∉ES§@£$€?"
_PROSE = [LABELS.index(symbol) for symbol in "§@£$€"]
_VARIANTS = {"𝐱": r"\mathbf{x}", "𝒙": r"\boldsymbol{x}", "𝛘": r"\boldsymbol{\chi}",
             "𝒴": r"\mathcal{Y}"}


def variant(label, symbol, confidence):
    if (symbol == "𝒴" and label in ("y", "Y") and confidence >= .99
            or symbol in "𝐱𝒙𝛘" and label in ("x", "X", r"\chi") and confidence >= .985):
        return _VARIANTS[symbol]
    return None


def confirmed_weight(label, views):
    """A second threshold may support weight, never a change of alphabet."""
    if len(views) < 2:
        return None
    symbol = views[0][0]
    same = (label == r"\chi" and symbol == "𝛘" or label == "x" and symbol in "𝐱𝒙")
    if not same or any(s != symbol or p < .9 for s, p in views):
        return None
    if sum(p for _, p in views) / len(views) >= (.94 if symbol == "𝛘" else .965):
        return _VARIANTS[symbol]
    return None


def _heavy_delimiters(i, labels, boxes, ink):
    """Keep normal variables in uniformly heavy type, e.g. a bold heading."""
    if (i == 0 or i+1 == len(labels) or (labels[i-1], labels[i+1]) not in
            (("(", ")"), ("[", "]"))):
        return False
    for j in (i-1, i+1):
        x, y, r, b = boxes[j]
        # A thick delimiter on both sides is evidence of the weight of
        # the entire expression. A one-pixel stroke is inconclusive.
        if (ink[y:b, x:r] > 100).sum() < max(2.5, .085*(b-y)) * (b-y):
            return False
    return True


class VariantReader:
    """Keep the original alphabet and book features independent of weight."""

    def __init__(self):
        self._model = None

    def predict(self, images, *, protect_prose=False):
        if self._model is None:
            self._model = _spatial.session(Path(__file__).with_name("models") / "variants.onnx")
            if self._model.get_modelmeta().custom_metadata_map.get("labels") != LABELS:
                raise ValueError("Incompatible FastIMR variant vocabulary")
        pixels = np.stack([_engine.fit_glyph(ink) for ink in images])[:, None]
        scores, = self._model.run(None, {"ink": pixels})
        # A genuine sign can be the runner-up to the catch-all class,
        # particularly in heavy or slanted type. Check every view.
        if protect_prose and np.any(scores[:, _PROSE].sum(axis=1) > .12):
            return None
        return [(LABELS[row.argmax()], float(row.max())) for row in scores]

    def styled(self, labels, levels, boxes, ink, cache):
        indices = [i for i, label in enumerate(labels)
                   if label in ("x", "X", r"\chi", "y", "Y") and not levels[i]
                   and boxes[i][3]-boxes[i][1] >= 12]
        missing = [boxes[i] for i in indices if boxes[i] not in cache]
        if missing:
            pred = self.predict([ink[y:b, x:r] for x, y, r, b in missing])
            cache.update(zip(missing, pred, strict=True))
        replacements = {}
        for i in indices:
            b = boxes[i]
            symbol, score = cache[b]
            styled = variant(labels[i], symbol, score)
            if styled is None and symbol in "𝐱𝒙𝛘" and score >= .90:
                # Check that the stroke weight survives removal of the
                # grey edge. Ink includes antialiasing and paper tint.
                x, y, r, bottom = b
                if (b, "binary") not in cache:
                    binary = np.where(ink[y:bottom, x:r] > 115, 255, 0).astype(np.uint8)
                    cache[b, "binary"] = self.predict([binary])[0]
                styled = confirmed_weight(labels[i], (cache[b], cache[b, "binary"]))
            if styled and (styled == r"\mathcal{Y}" or not _heavy_delimiters(i, labels, boxes, ink)):
                replacements[i] = styled
        return [replacements.get(i, label) for i, label in enumerate(labels)] if replacements else None
