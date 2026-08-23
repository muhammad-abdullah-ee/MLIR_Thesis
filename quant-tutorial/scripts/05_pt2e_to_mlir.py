#!/usr/bin/env python3
# =============================================================================
# 05_pt2e_to_mlir.py
#
# GOAL: f32 PyTorch model → quantized MLIR (int8) — fully automated, no
#       hand-written MLIR required.
#
# THIS IS THE WORKING PIPELINE
# ----------------------------
# PyTorch 2.x has two quantization APIs:
#
#   OLD (deprecated): torch.ao.quantization.prepare / convert
#     - Packs weights into a C++ struct (LinearPackedParamsBase)
#     - torch.export cannot trace C++ structs → export fails
#     - DO NOT USE for MLIR export
#
#   NEW (PT2E — PyTorch 2 Export):
#     - Keeps weights as plain torch.Tensor throughout
#     - torch.export can trace plain tensors → export succeeds
#     - USE THIS for MLIR export
#
# FIVE STEPS
# ----------
#   1. torch.export.export(float_model, (x,))
#         Captures the full computation graph as an ExportedProgram.
#         No quantization yet — still f32.
#
#   2. ep.module() + prepare_pt2e(gm, quantizer)
#         Inserts observer nodes into the graph.
#         Observers will measure the range of each activation during calibration.
#
#   3. Calibration loop — gm(real_data)
#         Observers record min/max for each tensor.
#         IMPORTANT: use the SAME batch size as in step 1 (shape guard).
#
#   4. convert_pt2e(gm)
#         Replaces observers with scale/zero_point constants.
#         Inserts quantize (f32→i8) and dequantize (i8→f32) ops around each
#         layer.  Weights are left as plain i8 tensors.
#
#   5. export_and_import(gm, x, output_type=OutputType.LINALG_ON_TENSORS)
#         torch-mlir lowers the quantized graph to linalg-on-tensors MLIR.
#         The output contains i8 tensor types, linalg.quantized_matmul,
#         and requantize epilogues — the int8 IR we want.
# =============================================================================

import os
import torch
import torch.nn as nn
from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
from torch.ao.quantization.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer, get_symmetric_quantization_config)
from torch_mlir.fx import export_and_import, OutputType

# ── Model ────────────────────────────────────────────────────────────────────
class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = SmallNet().eval()

# batch=1 here — the shape guard created in step 1 must match calibration
x = torch.randn(1, 8)

# ── Step 1: export the float model ───────────────────────────────────────────
print("Step 1 — Export float model")
ep = torch.export.export(model, (x,))
# ep.module() extracts a GraphModule (the graph representation needed by prepare_pt2e)
gm = ep.module()

# ── Step 2: insert observers ─────────────────────────────────────────────────
print("Step 2 — Insert observers (prepare_pt2e)")
quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
gm = prepare_pt2e(gm, quantizer)

# ── Step 3: calibrate ────────────────────────────────────────────────────────
print("Step 3 — Calibrate")
with torch.no_grad():
    for _ in range(100):
        # MUST use batch size 1 — torch.export recorded a shape guard for (1, 8)
        gm(torch.randn(1, 8))

# ── Step 4: convert (bake in scale/zp, replace observers with quant/dequant) ─
print("Step 4 — Convert (bake scale/zero_point)")
gm = convert_pt2e(gm)

# ── Step 5: lower to MLIR ────────────────────────────────────────────────────
print("Step 5 — Lower to linalg-on-tensors MLIR")
module = export_and_import(gm, x, output_type=OutputType.LINALG_ON_TENSORS)
mlir_text = module.operation.get_asm()

os.makedirs("mlir", exist_ok=True)
with open("mlir/quantized_model.mlir", "w") as f:
    f.write(mlir_text)
print("Saved to: mlir/quantized_model.mlir")

# ── Show what is in the generated IR ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Key ops in the generated quantized IR:")
print("=" * 60)

interesting = [
    "func.func @main",
    "linalg.quantized_matmul",  # dedicated int8 matmul op (i8 x i8 -> i32)
    "linalg.generic",
    "arith.sitofp",             # requantize: i32 -> f32 for scale multiply
    "arith.mulf",               # scale multiply
    "arith.fptosi",             # requantize: f32 -> i8
    "xi8",                      # int8 tensor type
    "xi32",                     # int32 tensor type
]
seen = set()
for line in mlir_text.splitlines():
    s = line.strip()
    for kw in interesting:
        if kw in s and kw not in seen:
            print(f"  [{kw}]  {s[:80]}")
            seen.add(kw)

print("""
What the generated IR shows:
  tensor<...xi8>           — weights and activations stored as int8
  linalg.quantized_matmul  — dedicated op: i8 x i8 -> i32 accumulation
                             (zero-points are passed as scalar arguments)
  linalg.generic (sitofp + mulf)
                           — requantize: i32 accumulator -> f32 -> i8
  tensor<1x8xf32> input    — the raw float input is quantized at entry
  tensor<1x4xf32> output   — the final output is dequantized at exit

This is the same structure as the hand-written mlir/int8_matmul.mlir,
generated automatically from the PyTorch model.
""")
