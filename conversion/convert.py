"""
ONNX (FER+ v8) -> Core ML conversion via onnx2torch bridge.

coremltools 7+ dropped direct ONNX support, so the modern path is:
    onnx file -> onnx2torch (torch.nn.Module) -> torch.jit.trace -> coremltools.convert

Input  tensor: name "Input3",        shape [1, 1, 64, 64], dtype float32, raw 0..255 grayscale.
Output tensor: name "Plus692_Output_0", shape [1, 8], raw logits.
Label order:  ["neutral","happiness","surprise","sadness","anger","disgust","fear","contempt"].

Result: FERPlus.mlpackage in this folder, with input "Input3" typed as a grayscale Image
(64x64), so the Vision framework on iOS can feed CVPixelBuffers directly.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx2torch import convert
import coremltools as ct

HERE = Path(__file__).resolve().parent
ONNX_PATH = HERE / "emotion-ferplus-8.onnx"
FIXED_ONNX_PATH = HERE / "emotion-ferplus-8-fixed.onnx"
OUT_PATH = HERE / "FERPlus.mlpackage"


def strip_dropout(model: "onnx.ModelProto") -> "onnx.ModelProto":
    """Remove Dropout nodes. In inference mode Dropout is identity, and onnx2torch
    doesn't support Dropout v7. We rewire each Dropout output to its input."""
    g = model.graph
    rename = {}
    keep = []
    for node in g.node:
        if node.op_type == "Dropout":
            data_in = node.input[0]
            data_out = node.output[0]
            rename[data_out] = data_in
            continue
        keep.append(node)
    del g.node[:]
    g.node.extend(keep)
    for node in g.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    for out in g.output:
        if out.name in rename:
            out.name = rename[out.name]
    return model


def fix_auto_pad(model: "onnx.ModelProto") -> "onnx.ModelProto":
    """Replace auto_pad=SAME_UPPER with explicit pads (onnx2torch limitation)."""
    from onnx import helper

    def _pads(kernel_shape, strides):
        pads_begin = []
        pads_end = []
        for k, s in zip(kernel_shape, strides):
            pad_total = max(k - s, 0)
            pads_begin.append(pad_total // 2)
            pads_end.append(pad_total - pad_total // 2)
        return pads_begin + pads_end

    for node in model.graph.node:
        if node.op_type not in ("Conv", "MaxPool", "AveragePool"):
            continue
        attrs = {a.name: a for a in node.attribute}
        auto_pad = attrs.get("auto_pad")
        if auto_pad is None or auto_pad.s != b"SAME_UPPER":
            continue
        kernel = list(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else [3, 3]
        strides = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
        new_pads = _pads(kernel, strides)
        node.attribute.remove(auto_pad)
        if "pads" in attrs:
            node.attribute.remove(attrs["pads"])
        node.attribute.append(helper.make_attribute("pads", new_pads))
    return model


def main() -> int:
    if not ONNX_PATH.exists():
        print(f"[!] ONNX model not found at {ONNX_PATH}", file=sys.stderr)
        return 1

    print(f"[1/4] Loading ONNX from {ONNX_PATH}")
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx_model = fix_auto_pad(onnx_model)
    onnx_model = strip_dropout(onnx_model)
    onnx.save(onnx_model, str(FIXED_ONNX_PATH))

    print("[2/4] Converting ONNX -> torch via onnx2torch")
    torch_model = convert(onnx_model)
    torch_model.eval()

    print("[3/4] Tracing torch model")
    example = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, example)

    print("[4/4] Converting traced torch -> Core ML")
    image_input = ct.ImageType(
        name="Input3",
        shape=(1, 1, 64, 64),
        color_layout=ct.colorlayout.GRAYSCALE,
        scale=1.0,
        bias=0.0,
    )

    mlmodel = ct.convert(
        traced,
        inputs=[image_input],
        outputs=[ct.TensorType(name="Plus692_Output_0")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
    )

    mlmodel.short_description = (
        "FER+ v8 (Emotion FERPlus). Input: 64x64 grayscale image. "
        "Output: 8 raw logits in order "
        "[neutral, happiness, surprise, sadness, anger, disgust, fear, contempt]."
    )
    mlmodel.author = "FER+ (Microsoft) via onnx -> torch -> Core ML"
    mlmodel.license = "MIT"

    if OUT_PATH.exists():
        import shutil
        if OUT_PATH.is_dir():
            shutil.rmtree(OUT_PATH)
        else:
            OUT_PATH.unlink()

    mlmodel.save(str(OUT_PATH))
    print(f"\n[OK] Saved {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
