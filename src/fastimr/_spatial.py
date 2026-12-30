"""Windowed 2D image-to-LaTeX recognition with a cached autoregressive decoder."""
import math
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

SIZE = (672, 192)
MAX_TOKENS = 256
BOS, PAD, EOS, UNKNOWN = 0, 1, 2, 3
JOINED_OPERAND = re.compile(
    r"(?<!\\)\\(i{1,3}nt|oint|sum|prod|partial|nabla|therefore|because|forall|exists)"
    r"([A-Za-z])(?![A-Za-z])"
)
MISSING_ARGUMENT = re.compile(
    r"\\(?:pmb|mathbf|mathrm|mathit|mathcal|mathbb|boldsymbol|frac|sqrt|overline|underline)"
    r"(?![A-Za-z])\s*(?=}|$)"
)


def prepare(image):
    """Preserve aspect ratio and use the black padding of the pretrained encoder."""
    gray = image.convert("L")
    bounds = ImageOps.autocontrast(gray).point(lambda v: 255 if v < 200 else 0).getbbox()
    if not bounds or gray.getextrema()[0] == gray.getextrema()[1]:
        return None
    ink = gray.crop(bounds)
    scale = min(SIZE[0] / ink.width, SIZE[1] / ink.height)
    w, h = int(ink.width * scale), int(ink.height * scale)
    if min(w, h) < 4:
        return None
    canvas = Image.new("L", SIZE, 0)
    canvas.paste(ink.resize((w, h), Image.Resampling.BILINEAR), ((SIZE[0]-w)//2, (SIZE[1]-h)//2))
    return ((np.asarray(canvas, dtype=np.float32) - .7931*255) / (.1738*255))[None, None]


def format_latex(text):
    """Preserve command boundaries when the decoder mixes compact and spaced TeX."""
    text = text.strip()
    if not re.search(r"\\(?:text\w*|operatorname|mbox|verb)\b", text):
        text = JOINED_OPERAND.sub(r"\\\1 \2", text)
        # Leave explicit space commands and whitespace inside words alone.
        text = re.sub(r"(?<!\\)([{}_^]) +", r"\1", text)
        text = re.sub(r"(?<!\\) +([{}_^])", r"\1", text)
    return text


def complete(text):
    """Reject open groups and environments even if the decoder emitted EOS."""
    if not text or MISSING_ARGUMENT.search(text) or text.endswith(("_", "^", "\\")):
        return False
    stack = []
    for match in re.finditer(r"\\(begin|end)\s*\{([^{}]+)\}|\\[A-Za-z]+|\\.|[{}]", text):
        command, name = match.groups()
        if command == "begin":
            stack.append(name.strip())
        elif command == "end":
            if not stack or stack.pop() != name.strip():
                return False
        elif match[0] == "{":
            stack.append(None)
        elif match[0] == "}":
            if not stack or stack.pop() is not None:
                return False
        elif match[0] in (r"\begin", r"\end"):
            return False
    return not stack


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class SpatialReader:
    def __init__(self, models, directory=None, *, single_pass=False):
        self.models = models
        self.single_pass = single_pass
        self.display = None
        self.cells = None
        root = Path(directory or os.environ.get("FASTIMR_SPATIAL_DIR") or
                    Path.home() / ".local/share/fastimr/spatial-v1").expanduser()
        for name in ("vision.onnx", "memory.onnx", "decoder.onnx", "tokenizer.json"):
            if not (root / name).is_file():
                raise FileNotFoundError(f"Missing {root / name}. Export the spatial base with "
                                        "training/export_spatial.py and set FASTIMR_SPATIAL_DIR.")
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError("Install fastimr[spatial] to use the 2D reader") from exc
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        specials = [self.tokenizer.id_to_token(i) for i in range(4)]
        if specials != ["<s>", "<pad>", "</s>", "<unk>"] or self.tokenizer.get_vocab_size() != 50000:
            raise ValueError("Incompatible spatial tokenizer")
        self.vision = session(root / "vision.onnx")
        self.adapter = session(models / "spatial.onnx")
        self.memory = session(root / "memory.onnx")
        self.decoder = session(root / "decoder.onnx")

    def decode(self, grid):
        memory, = self.memory.run(None, {"grid": grid})
        past = np.empty((8, 1, 16, 0, 72), dtype=np.float32)
        token = BOS
        tokens = []
        log_score = 0.
        for i in range(MAX_TOKENS):
            logits, past = self.decoder.run(None, {
                "token": np.array([[token]], dtype=np.int64),
                "position": np.array([[i]], dtype=np.int64),
                "memory": memory, "past": past,
            })
            token = int(logits.argmax())
            if token in (BOS, PAD, UNKNOWN) or not np.isfinite(logits[token]):
                return None
            if token == EOS:
                text = format_latex(self.tokenizer.decode(tokens, skip_special_tokens=True))
                if tokens and complete(text):
                    return text, math.exp(log_score / len(tokens))
                return None
            log_score -= math.log(float(np.exp(logits - logits[token]).sum()))
            tokens.append(token)
        return None

    def recognize(self, crop):
        image = prepare(crop)
        if image is None:
            return None
        grid, = self.vision.run(None, {"image": image})
        adapted, = self.adapter.run(None, {"grid": grid})
        return self.decode(adapted)

    def matrix_models(self):
        from . import _engine, _line

        if self.cells is None:
            self.cells = (_line.LineReader(self.models / "cells.onnx"),
                          _engine.Reader(self.models / "inline-book-paired.onnx"))
        return self.cells

    def structured(self, crop):
        from . import _display

        layout = _display.prepare(crop)
        if not layout:
            return None
        if self.display is None:
            self.display = _display.DisplayReader(self.models / "fragments.onnx")
        return self.display.read([layout])[0]

    def read(self, images):
        if self.single_pass:
            return [self.recognize(image) for image in images]
        from ._regions import recursive

        return [recursive(image, self.recognize, self.matrix_models, complete, self.structured)
                for image in images]
