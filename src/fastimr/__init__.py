"""Read cropped mathematics on the CPU."""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Iterable

from PIL import Image

from . import _display, _engine, _expression, _line, _multiline, _scientific, _spatial
from ._alphabet import InlineVerifier
from ._book import BookReader

__all__ = ["BookReader", "InlineVerifier", "Reader", "Reading", "Result"]
Crop = str | PathLike[str] | Image.Image


@dataclass(frozen=True)
class Reading:
    latex: str
    confidence: float


@dataclass(frozen=True)
class Result(Reading):
    """First choice, score for the crop containing math, and other candidates."""

    math_score: float | None
    alternatives: tuple[Reading, ...]


def _prepare(crop: Crop, mode: str):
    if not isinstance(crop, Image.Image):
        with Image.open(crop) as image:
            return _prepare(image, mode)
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
        return _display.prepare(crop)
    if mode == "line":
        return _line.prepare_equation(crop)
    try:
        return _engine.prepare(crop)
    except ValueError:  # Blank or too wide to normalize.
        return None


class Reader:
    """Load the selected ONNX models once and reuse them across calls."""

    def __init__(self, mode: str = "inline", *, spatial_dir: str | PathLike[str] | None = None,
                 single_pass: bool = False):
        if single_pass and mode != "spatial":
            raise ValueError("single_pass requires mode='spatial'")
        if spatial_dir is not None and mode != "spatial":
            raise ValueError("spatial_dir requires mode='spatial'")
        models = Path(__file__).with_name("models")
        self._mode = mode
        if mode == "inline":
            self._reader = _expression.InlineReader(models)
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

    def _result(self, output) -> Result | None:
        if self._mode in ("line", "display", "spatial", "scientific", "multiline", "expression"):
            if output is None:
                return None
            latex, confidence = output
            return Result(latex, confidence, None, ())
        if output["math"] < _engine.MATH_THRESHOLD or not output["readings"]:
            return None
        choices = [Reading(r["text"], float(r["confidence"])) for r in output["readings"]]
        best = choices[0]
        return Result(best.latex, best.confidence, float(output["math"]), tuple(choices[1:]))

    def recognize(self, crop: Crop) -> Result | None:
        """Return the best reading or None if no math reading was accepted."""
        return self.recognize_many([crop])[0]

    def recognize_many(self, crops: Iterable[Crop]) -> list[Result | None]:
        """Read an iterable of paths or Pillow images, preserving input order."""
        results = []
        batch, positions = [], []

        def flush():
            if not batch:
                return
            for index, output in zip(positions, self._reader.read(batch), strict=True):
                results[index] = self._result(output)
            batch.clear()
            positions.clear()

        for crop in crops:
            pixels = _prepare(crop, self._mode)
            if pixels is not None:
                positions.append(len(results))
                batch.append(pixels)
            results.append(None)
            if len(batch) == 32:
                flush()
        flush()
        return results
