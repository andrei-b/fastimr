"""Export the best single-line checkpoint and verify dynamic ONNX shapes."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from fastimr import _line
from train import LineModel


def export(checkpoint, output, symbols=_line.SYMBOLS, max_width=_line.WIDTH):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = LineModel()
    if len(symbols) != len(_line.SYMBOLS):
        model.head = torch.nn.Linear(192, len(symbols))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    example = torch.rand(1, 1, _line.HEIGHT, 192)
    torch.onnx.export(model, example, output, opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch", 3: "width"},
                                    "logits": {0: "batch", 1: "steps"}})
    graph = onnx.load(output)
    onnx.helper.set_model_props(graph, {"symbols": " ".join(symbols)})
    onnx.checker.check_model(graph)
    onnx.save(graph, output)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for width in range(64, max_width + 1, 64):
        x = torch.rand(2, 1, _line.HEIGHT, width)
        logits = session.run(None, {"image": x.numpy()})[0]
        np.testing.assert_allclose(logits, model(x).detach().numpy(), atol=2e-4, rtol=2e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
