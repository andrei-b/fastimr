"""Estimate correctness of a complete inline reading, independently of selection."""

import json
import math
from pathlib import Path

from . import _book, _notation, _print, _print_segments


_DEFAULT = Path(__file__).with_name("models") / "inline-confidence.json"
_INDEX = {label: i for i, label in enumerate(_print.LABELS)}
_FEATURES = (
    "bias", "log_odds", "book", "print", "count_support", "extra", "missing",
    "positions", "mean", "weakest", "certainty", "agreement", "opposition", "loss",
)


class ConfidenceModel:
    """Score an already chosen inline formula for review.

    The label used for fitting is exact agreement with a reviewed reading,
    including scripts and punctuation. This score is conditional on a formula
    crop, and does not measure whether the crop contains mathematics.
    """

    def __init__(self, path=None):
        data = json.loads((_DEFAULT if path is None else Path(path)).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Invalid inline confidence model")
        weights = data.get("weights")
        if (not isinstance(weights, dict) or set(weights) != set(_FEATURES)
                or not all(type(v) in (float, int) and -100 <= v <= 100 for v in weights.values())):
            raise ValueError("Invalid inline confidence weights")
        self.weights = tuple(weights[name] for name in _FEATURES)
        self._glyphs = None

    def _visual(self, image, latex):
        # Check the final text against the original pixels even if it came
        # from a different decoder. Never run recognition recursively here.
        empty = (0.,) * 10
        if latex.startswith("‘") and latex.endswith("’"):
            ink = _print_segments._normalize(image)
            if ink is None or not (inside := _print_segments._quoted_span(ink)):
                return empty
            image = image.crop((inside[0], 0, inside[1], image.height))
            latex = latex[1:-1]
        try:
            labels, roles = _book._tokens(latex)
        except ValueError:
            return empty
        ink = _print_segments._normalize(image)
        if ink is None:
            return empty
        n = len(labels)
        views, counts = set(), []
        thresholds = (80, 140, 45)
        for threshold in thresholds:
            proposals = list(_print_segments._bounds(ink, threshold))
            if proposals:
                counts.append(min((len(v) for v in proposals), key=lambda k: abs(n-k)))
                views.update(v for v in proposals if len(v) == n)
        support = (counts.count(n) / len(thresholds),
                   min(3, max(0, max(counts, default=n)-n)),
                   min(3, max(0, n-min(counts, default=n))))
        if not views:
            return support + empty[3:]
        if self._glyphs is None:
            self._glyphs = _print.GlyphModel()
        scores = _print._classify(self._glyphs, ink, views)

        def measure(boxes):
            top = min(b[1] for b in boxes)
            height = max(b[3] for b in boxes) - top
            positions = _notation.roles(labels, boxes, top, height) == roles
            rows = [scores[b][0] for b in boxes]
            expected = [float(row[_INDEX[c]]) for row, c in zip(rows, labels, strict=True)]
            best = [float(row.max()) for row in rows]
            gap = max(a-b for a, b in zip(best, expected, strict=True))
            weakest = min(expected)
            return (positions, sum(expected)/n, weakest, min(best), gap == 0., gap,
                    min(5., -math.log(weakest+1e-5)))

        # Prefer evidence for the entire formula, including its weakest
        # glyph. A single broken index should count even on a long line.
        evidence = max(map(measure, sorted(views)), key=lambda v: v[1] + .25*v[2] + .08*v[0])
        return support + evidence

    def features(self, image, latex, confidence, *, verification=None):
        """Return the same evidence for fitting and inference."""
        if not isinstance(latex, str) or not latex.strip() or not 0 <= confidence <= 1:
            raise ValueError("Expected a nonempty reading and score between zero and one")
        odds = math.log((confidence+.0005) / (1.0005-confidence))
        return (1., odds, verification == "book-glyphs", verification == "print",
                *self._visual(image, latex))

    def estimate(self, image, latex, confidence, *, verification=None):
        """Estimate the probability of an exact reading on a PIL image."""
        values = self.features(image, latex, confidence, verification=verification)
        score = math.fsum(w*x for w, x in zip(self.weights, values, strict=True))
        return 1. / (1. + math.exp(-max(-30., min(30., score))))
