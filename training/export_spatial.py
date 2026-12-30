"""Export the frozen vision and decoder components for CPU-only FastIMR inference."""
import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from spatial_data import load_model
from train_spatial import SpatialAdapter


class Vision(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, image):
        return self.encoder(pixel_values=image.repeat(1, 3, 1, 1), return_dict=True).last_hidden_state


def heads(x):
    return x.reshape(1, -1, 16, x.shape[-1] // 16).transpose(1, 2)


class CrossMemory(nn.Module):
    """Project the 126 spatial features once per crop for all eight layers."""

    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, grid):
        return torch.stack([torch.cat([heads(layer.encoder_attn.k_proj(grid)),
                                      heads(layer.encoder_attn.v_proj(grid))], -1)
                            for layer in self.layers])


def attend(module, x, memory):
    query = heads(module.q_proj(x))
    key, value = memory[..., :24], memory[..., 24:]
    weights = (query @ key.transpose(-1, -2) * (24 ** -.5)).softmax(-1)
    return module.out_proj((weights @ value).reshape(1, 1, 768))


class Step(nn.Module):
    """Decode one token using cached self-attention keys and values."""

    def __init__(self, decoder):
        super().__init__()
        self.body = decoder.model.decoder
        self.output = decoder.lm_head

    def forward(self, token, position, memory, past):
        x = self.body.embed_tokens(token) + F.embedding(position+2, self.body.embed_positions.weight)
        x = self.body.layernorm_embedding(x)
        states = []
        for i, layer in enumerate(self.body.layers):
            norm = layer.self_attn_layer_norm(x)
            attn = layer.self_attn
            kv = torch.cat([heads(attn.k_proj(norm)), heads(attn.v_proj(norm))], -1)
            history = torch.cat([past[i], kv], 2)
            states.append(history)
            x = x + attend(attn, norm, history)
            x = x + attend(layer.encoder_attn, layer.encoder_attn_layer_norm(x), memory[i])
            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
        return self.output(self.body.layer_norm(x))[0, 0], torch.stack(states)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def export(module, args, path, inputs, outputs, axes=None):
    torch.onnx.export(module.eval(), args, path, opset_version=17, input_names=inputs,
                      output_names=outputs, dynamic_axes=axes)
    print("exported", path.name, flush=True)
    return session(path)


@torch.no_grad()
def export_base(source, weights, out):
    for name, expected in {
        "model.safetensors": "9244e2565585c0f89bc3a6eeeea080ef3c588375fc0d536074fe88e80b917cda",
        "tokenizer.json": "f8e29e3c3a8017f067b62a3d2d9211bb4cebc08a25afe58d3a6069981e3684d6",
    }.items():
        digest = hashlib.sha256()
        with (weights / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Expected the UniMERNet small 2503 version of {name}")
    out.mkdir(exist_ok=True, parents=True)
    model = load_model(source, weights)
    vision = Vision(model.get_encoder())
    image = torch.randn(1, 1, 192, 672)
    grid = vision(image)
    encoder = export(vision, (image,), out / "vision.onnx", ["image"], ["grid"])
    actual, = encoder.run(None, {"image": image.numpy()})
    np.testing.assert_allclose(actual, grid.numpy(), rtol=.002, atol=.002)
    del encoder
    projection = CrossMemory(model.decoder.model.decoder.layers)
    memory = projection(grid)
    projected = export(projection, (grid,), out / "memory.onnx", ["grid"], ["memory"])
    actual, = projected.run(None, {"grid": grid.numpy()})
    np.testing.assert_allclose(actual, memory.numpy(), rtol=.0005, atol=.0005)
    del projected
    tokens = model.tokenizer.tokenizer(r"\frac{x^{2}}{y}", return_tensors="pt").input_ids
    ref = model.decoder(input_ids=tokens, encoder_hidden_states=grid, use_cache=False).logits
    decoder = Step(model.decoder)
    past = torch.zeros(8, 1, 16, 1, 72)
    step = export(decoder, (tokens[:, :1], torch.ones(1, 1, dtype=torch.long), memory, past),
                  out / "decoder.onnx", ["token", "position", "memory", "past"], ["logits", "present"],
                  {"past": {3: "history"}, "present": {3: "history_plus_one"}})
    state = past[:, :, :, :0].numpy()
    for i, token in enumerate(tokens[0]):
        logits, state = step.run(None, {"token": token.reshape(1, 1).numpy(), "position": np.array([[i]]),
                                        "memory": actual, "past": state})
        np.testing.assert_allclose(logits, ref[0, i].numpy(), atol=.002, rtol=.002)
    shutil.copyfile(weights / "tokenizer.json", out / "tokenizer.json")
    print("verified autoregressive decoder", tokens.size(1), "steps", flush=True)


def export_adapter(checkpoint, output):
    module = SpatialAdapter()
    with np.load(checkpoint, allow_pickle=False) as data:
        module.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    grid = torch.randn(1, 126, 768)
    graph = export(module, (grid,), output, ["grid"], ["adapted"])
    actual, = graph.run(None, {"grid": grid.numpy()})
    np.testing.assert_allclose(actual, module(grid).detach().numpy(), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    base = commands.add_parser("base")
    for name in ("source", "weights", "output"):
        base.add_argument(name, type=Path)
    adapter = commands.add_parser("adapter")
    adapter.add_argument("checkpoint", type=Path)
    adapter.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(606)
    if args.command == "base":
        export_base(args.source, args.weights, args.output)
    else:
        export_adapter(args.checkpoint, args.output)
