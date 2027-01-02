"""Read cropped mathematics on the CPU."""

from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Iterable

from PIL import Image

from . import _display, _engine, _expression, _line, _multiline, _scientific, _spatial
from ._alphabet import InlineVerifier
from ._book import BookReader
from .confidence import ConfidenceModel

__all__ = ["BookReader", "ConfidenceModel", "InlineVerifier", "Reader", "Reading", "Result"]
Crop = str | PathLike[str] | Image.Image


@dataclass(frozen=True)
class Reading:
    latex: str
    confidence: float


@dataclass(frozen=True)
class Result(Reading):
    """First choice, math gate, alternatives and optional inline review score."""

    math_score: float | None
    alternatives: tuple[Reading, ...]
    # Keep equality and hashing of the underlying reading independent
    # of whether the caller has calibrated it for a particular book.
    review_confidence: float | None = field(default=None, compare=False)


def _prepare(crop: Crop, mode: str, *, equation_rows=False):
    if not isinstance(crop, Image.Image):
        with Image.open(crop) as image:
            return _prepare(image, mode, equation_rows=equation_rows)
    if "A" in crop.getbands() or "transparency" in crop.info:
        rgba = crop.convert("RGBA")
        crop = Image.new("RGB", rgba.size, "white")
        crop.paste(rgba, mask=rgba.getchannel("A"))
    if mode == "inline":
        return _expression.prepare_inline(crop)
    if mode == "expression":
        return _expression.prepare_expression(crop)
    if mode == "spatial":
        return crop.convert("L")
    if mode == "scientific":
        return _scientific.prepare(crop)
    if mode == "multiline":
        return _multiline.prepare(crop)
    if mode == "display":
        return _display.prepare(crop, equation_rows=equation_rows)
    if mode == "line":
        return _line.prepare_equation(crop)
    try:
        return _engine.prepare(crop)
    except ValueError:  # Blank or too wide to normalize.
        return None


class Reader:
    """Load the selected ONNX models once and reuse them across calls."""

    def __init__(self, mode: str = "inline", *, spatial_dir: str | PathLike[str] | None = None,
                 single_pass: bool = False, confidence_model: ConfidenceModel | None = None):
        if confidence_model is not None and mode != "inline":
            raise ValueError("confidence_model requires mode='inline'")
        if single_pass and mode != "spatial":
            raise ValueError("single_pass requires mode='spatial'")
        if spatial_dir is not None and mode != "spatial":
            raise ValueError("spatial_dir requires mode='spatial'")
        models = Path(__file__).with_name("models")
        self._mode = mode
        if mode == "inline":
            self._reader = _expression.InlineReader(models)
            self.confidence_model = confidence_model or ConfidenceModel()
        elif mode == "expression":
            self._reader = _expression.ExpressionReader(models / "expression.onnx")
        elif mode == "script":
            self._reader = _engine.Reader(models / "inline-book-paired.onnx")
        elif mode == "line":
            self._reader = _line.EquationReader(models)
        elif mode == "display":
            self._reader = _display.DisplayReader(models / "fragments.onnx")
        elif mode == "spatial":
            self._reader = _spatial.SpatialReader(models, spatial_dir, single_pass=single_pass)
        elif mode == "scientific":
            self._reader = _scientific.ScientificReader(models / "scientific.onnx")
        elif mode == "multiline":
            self._reader = _multiline.MultilineReader(models)
        else:
            raise ValueError("mode must be 'inline', 'script', 'expression', 'line', 'display', "
                             "'spatial', 'scientific' or 'multiline'")

    def _result(self, output, pixels) -> Result | None:
        if self._mode in ("line", "display", "spatial", "scientific", "multiline", "expression"):
            if output is None:
                return None
            latex, confidence = output
            return Result(latex, confidence, None, ())
        if output["math"] < _engine.MATH_THRESHOLD or not output["readings"]:
            return None
        choices = [Reading(r["text"], float(r["confidence"])) for r in output["readings"]]
        best = choices[0]
        review = None
        if self._mode == "inline":
            review = self.confidence_model.estimate(pixels.expression[0], best.latex, best.confidence)
        return Result(best.latex, best.confidence, float(output["math"]), tuple(choices[1:]), review)

    def recognize(self, crop: Crop, *, book: BookReader | None = None, equation_rows: bool = False) -> Result | None:
        """Return the best reading or None if no math reading was accepted."""
        return self.recognize_many([crop], book=book, equation_rows=equation_rows)[0]

    def recognize_many(self, crops: Iterable[Crop], *, book: BookReader | None = None,
                       equation_rows: bool = False) -> list[Result | None]:
        """Read in input order. An optional book applies only to this call.

        Inline mode still requires its usual math score. Display mode uses
        the book to check uncertain glyphs within the geometric layout.
        Set equation_rows in display mode to also try isolated printed
        rows with physical equals signs on the scan.
        """
        if equation_rows and self._mode != "display":
            raise ValueError("equation_rows requires mode='display'")
        if book is not None and self._mode not in ("inline", "display"):
            raise ValueError("book requires mode='inline' or mode='display'")
        results = []
        batch, positions = [], []

        def flush():
            if not batch:
                return
            outputs = self._reader.read(batch) if book is None else self._reader.read(batch, book=book)
            for index, output, pixels in zip(positions, outputs, batch, strict=True):
                results[index] = self._result(output, pixels)
            batch.clear()
            positions.clear()

        for crop in crops:
            pixels = _prepare(crop, self._mode, equation_rows=equation_rows)
            if pixels is not None:
                positions.append(len(results))
                batch.append(pixels)
            results.append(None)
            if len(batch) == 32:
                flush()
        flush()
        return results
