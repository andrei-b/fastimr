"""Read short, cropped mathematical expressions on the CPU."""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Iterable

from PIL import Image

from . import _engine

__all__ = ["Reader", "Reading", "Result"]
Crop = str | PathLike[str] | Image.Image


@dataclass(frozen=True)
class Reading:
    latex: str
    confidence: float


@dataclass(frozen=True)
class Result(Reading):
    """First choice, score for the crop containing math, and other candidates."""

    math_score: float
    alternatives: tuple[Reading, ...]


def _prepare(crop: Crop):
    if not isinstance(crop, Image.Image):
        with Image.open(crop) as image:
            return _prepare(image)
    if "A" in crop.getbands() or "transparency" in crop.info:
        rgba = crop.convert("RGBA")
        crop = Image.new("RGB", rgba.size, "white")
        crop.paste(rgba, mask=rgba.getchannel("A"))
    try:
        return _engine.prepare(crop)
    except ValueError:  # Blank or too wide to normalize.
        return None


class Reader:
    """Load the bundled ONNX models once and reuse them across calls."""

    def __init__(self):
        model = Path(__file__).with_name("models") / "inline-book-paired.onnx"
        self._reader = _engine.Reader(model)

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
                if output["math"] < _engine.MATH_THRESHOLD or not output["readings"]:
                    continue
                choices = [Reading(r["text"], float(r["confidence"])) for r in output["readings"]]
                best = choices[0]
                results[index] = Result(best.latex, best.confidence, float(output["math"]),
                                        tuple(choices[1:]))
            batch.clear()
            positions.clear()

        for crop in crops:
            pixels = _prepare(crop)
            if pixels is not None:
                positions.append(len(results))
                batch.append(pixels)
            results.append(None)
            if len(batch) == 32:
                flush()
        flush()
        return results
