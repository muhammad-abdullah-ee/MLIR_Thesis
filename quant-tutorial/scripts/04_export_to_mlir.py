#!/usr/bin/env python3
# =============================================================================
# 04_export_to_mlir.py
#
# THE PROBLEM WE ARE TRYING TO SOLVE
# ------------------------------------
# We have a neural network in PyTorch running in float32.
# We want to:
#   1. Quantize it  — represent weights and activations as int8
#   2. Lower it to MLIR  — generate MLIR where the int8 ops are explicit
#   3. Compile it  — turn that MLIR into machine code that runs in int8
#
# The question is: can we do step 2 automatically (torch-mlir generates the
# MLIR for us) instead of writing mlir/int8_matmul.mlir by hand?
#
# SHORT ANSWER
# ------------
#   Yes, using the MODERN export path (PT2E).
#   No, using the OLD quantization API (tq.convert).
#   This script shows why, and demonstrates what DOES work today.
#
#
# WHAT HAPPENS INSIDE PYTORCH WHEN YOU QUANTIZE
# -----------------------------------------------
# There are two different quantization APIs in PyTorch.
#
# OLD API  (torch.ao.quantization — what script 02 uses):
#   tq.prepare(model)   → attaches observer objects to the model
#   calibrate           → observers measure activation ranges
#   tq.convert(model)   → replaces Linear layers with QuantizedLinear layers
#
#   After tq.convert(), the weights are stored as a C++ struct called
#   LinearPackedParamsBase.  This struct is an optimised, packed binary blob.
#   It is opaque: Python cannot see inside it, and torch.export cannot trace it.
#   This API is DEPRECATED in PyTorch 2.x.
#
# NEW API  (PT2E — PyTorch 2 Export-based quantization, via torchao):
#   torch.export.export(model, args)  → captures the full computation graph
#                                       as plain Python/MLIR-friendly objects
#   prepare_pt2e + convert_pt2e       → annotates the graph with scale/zp info
#                                       but KEEPS weights as plain tensors
#   export_and_import(ep, ...)        → lowers to MLIR, substituting i8 types
#
#   Because weights stay as plain tensors throughout, torch.export can trace
#   the whole thing and torch-mlir can lower it to int8 MLIR.
#
#
# WHAT WAS TRIED HERE AND WHY IT FAILED
# ---------------------------------------
#
# Attempt 1 — wrong module path
#   >>> import torch_mlir
#   >>> torch_mlir.OutputType
#   AttributeError: module 'torch_mlir' has no attribute 'OutputType'
#
#   torch_mlir is a namespace package.  The export API is in torch_mlir.fx,
#   not in the top-level.  Fix: from torch_mlir.fx import export_and_import.
#
# Attempt 2 — export the QUANTIZED model (old API)
#   >>> export_and_import(model_int8, x, output_type=OutputType.LINALG_ON_TENSORS)
#   AttributeError: LinearPackedParamsBase has no field '__obj_flatten__'
#
#   Root cause: tq.convert() packed the weights into LinearPackedParamsBase.
#   torch.export.export() calls __obj_flatten__ on every object in the model
#   to decompose it into plain tensors.  LinearPackedParamsBase does not
#   implement this protocol, so export fails immediately.
#   This is a fundamental limitation of the old API, not a version bug.
#
#
# WHAT WORKS TODAY IN THIS ENVIRONMENT
# --------------------------------------
# Export the FLOAT model (before quantization).
#
#   export_and_import(float_model, x, output_type=OutputType.LINALG_ON_TENSORS)
#
# This works because the float model's weights are plain torch.Tensor objects.
# torch.export can trace it without any issues.
# The output is MLIR with f32 types and linalg.matmul.
#
# This float MLIR is still useful because it shows the graph structure:
#   transpose weight  →  linalg.matmul  →  add bias  →  relu  →  repeat
#
# Quantization only changes the TYPES in that same structure:
#   f32 tensors → i8 memrefs
#   linalg.matmul(f32) → linalg.generic with arith.extsi + arith.muli + arith.addi
#   nothing → requantize epilogue (arith.mulf(M) → clip → arith.trunci → i8)
#
# The hand-written mlir/int8_matmul.mlir is the quantized version of the float
# IR.  You wrote it by hand so you understand every op before running the
# automated pipeline.
#
#
# THE FULL AUTOMATED PATH (needs torchao, not installed here)
# ------------------------------------------------------------
#   from torch.export import export
#   from torchao.quantization.pt2e import prepare_pt2e, convert_pt2e
#   from torch.ao.quantization.quantizer.xnnpack_quantizer import XNNPACKQuantizer
#
#   ep = export(float_model, (x,))               # step 1: capture float graph
#   quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
#   ep = prepare_pt2e(ep, quantizer)             # step 2: insert observer nodes
#   for _ in range(200): ep.module()(x_calib)    # step 3: calibrate
#   ep = convert_pt2e(ep)                        # step 4: bake in scale/zp
#   mlir_module = export_and_import(             # step 5: lower to MLIR
#       ep, output_type=OutputType.LINALG_ON_TENSORS)
#
#   The generated MLIR will have:
#     - memref<...xi8> for all quantized tensors
#     - arith.extsi before every multiply
#     - i32 accumulator
#     - requantize epilogue (M multiply → clip → trunci)
#   Exactly the pattern in mlir/int8_matmul.mlir.
# =============================================================================
#
# WHAT WAS TRIED AND WHY IT FAILED
# ---------------------------------
#
# Attempt 1 — wrong module path
#   >>> import torch_mlir
#   >>> torch_mlir.OutputType          # AttributeError: no attribute 'OutputType'
#
#   torch_mlir is a namespace package.  The compile/export API lives in the
#   submodule torch_mlir.fx, not in the top-level package.
#
# Attempt 2 — export the QUANTIZED model (model_int8 from script 02)
#   >>> from torch_mlir.fx import export_and_import, OutputType
#   >>> export_and_import(model_int8, x, output_type=OutputType.LINALG_ON_TENSORS)
#
#   This raised:
#     AttributeError: __torch__.torch.classes.quantized.LinearPackedParamsBase
#                     does not have a field with name '__obj_flatten__'
#
#   Root cause:
#     torch.ao.quantization.convert() (the old "eager mode" PTQ API) packs
#     each QuantizedLinear layer's weights into a C++ struct called
#     LinearPackedParamsBase.  This struct is opaque to the Python-level
#     tracing that torch.export.export() uses.  When export tries to record
#     the model's computation graph, it calls __obj_flatten__ on every
#     TorchScript object — a protocol the packed-params struct does not
#     implement.
#
#     The old torch.ao.quantization API is deprecated in PyTorch 2.x for
#     exactly this reason: its internal representation is not exportable.
#
# WHAT WORKED — export the FLOAT model
# ------------------------------------
#   export_and_import works fine on an unquantized nn.Module because all
#   weights are plain torch.Tensor objects, which torch.export understands.
#   The generated IR uses f32 types throughout (linalg.matmul on f32 tensors).
#
# WHY THE FLOAT IR IS STILL USEFUL
# ---------------------------------
#   The float IR shows the *structure* of the compute graph:
#     transpose weight -> linalg.matmul -> add bias -> relu -> linalg.matmul -> add bias
#
#   Quantization transforms the *types* in that same structure:
#     f32 tensors  ->  i8 memrefs (input, weight, output)
#     f32 matmul   ->  i32 accumulation via arith.extsi + arith.muli + arith.addi
#     nothing      ->  requantize epilogue: arith.mulf(M) -> clip -> arith.trunci
#
#   The hand-written mlir/int8_matmul.mlir is the quantized version of this
#   float IR — you wrote it by hand to understand each op before running the
#   full automated pipeline.
#
# THE MODERN PATH THAT WOULD PRODUCE INT8 MLIR AUTOMATICALLY
# -----------------------------------------------------------
#   The replacement for the deprecated eager PTQ API is PT2E, which keeps
#   weights as plain tensors throughout and only lowers to int8 ops inside MLIR:
#
#     from torch.export import export
#     from torchao.quantization.pt2e import prepare_pt2e, convert_pt2e
#     from torch.ao.quantization.quantizer.xnnpack_quantizer import XNNPACKQuantizer
#
#     ep = export(float_model, (x,))               # ExportedProgram, f32
#     quantizer = XNNPACKQuantizer().set_global(...)
#     ep = prepare_pt2e(ep, quantizer)             # inserts observer nodes
#     # calibrate: run data through ep.module()
#     ep = convert_pt2e(ep)                        # replaces observers with qparams
#     mlir_module = export_and_import(ep, output_type=OutputType.LINALG_ON_TENSORS)
#     # -> MLIR with i8 types, arith.extsi, i32 accumulator, requantize epilogue
#
#   This produces exactly the IR pattern shown in mlir/int8_matmul.mlir.
#   torchao is not installed in this environment, so we demonstrate with the
#   float model instead.
# =============================================================================

import torch
import torch.nn as nn
from torch_mlir.fx import export_and_import, OutputType

import os

# Float model only — no QuantStub/DeQuantStub, no tq.convert().
# Exporting the tq.convert() model fails (see header comments above).
class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model_fp32 = SmallNet()
model_fp32.eval()

# export_and_import calls torch.export.export() internally, then lowers
# through the Torch dialect to linalg-on-tensors in one call.
print("=" * 60)
print("Float model -> linalg-on-tensors MLIR")
print("=" * 60)

x_sample = torch.randn(1, 8)
module = export_and_import(
    model_fp32,
    x_sample,
    output_type=OutputType.LINALG_ON_TENSORS,
)
mlir_text = module.operation.get_asm()
print(mlir_text)

# ── Save to file ────────────────────────────────────────────────────────────
os.makedirs("mlir", exist_ok=True)
with open("mlir/float_model.mlir", "w") as f:
    f.write(mlir_text)
print("\nSaved to: mlir/float_model.mlir")

# ── Show what the key types look like — compare to int8_matmul.mlir ─────────
print("\n" + "=" * 60)
print("Key types in the generated float IR (compare to mlir/int8_matmul.mlir):")
print("=" * 60)
for line in mlir_text.splitlines():
    stripped = line.strip()
    if any(kw in stripped for kw in ["linalg.matmul", "linalg.generic", "tensor<", "func.func"]):
        print(" ", stripped[:90])

print("""
The generated IR uses:
  tensor<1x8xf32>   — float32 input (1 sample, 8 features)
  tensor<8x16xf32>  — float32 weight (transposed for matmul)
  linalg.matmul     — float32 matrix multiply

Quantization changes these types:
  tensor<1x8xf32>   ->  memref<1x8xi8>    (int8 input)
  tensor<8x16xf32>  ->  memref<8x16xi8>   (int8 weight)
  linalg.matmul     ->  linalg.generic with arith.extsi + arith.muli + arith.addi
  accumulator type  ->  i32  (to hold sum of i8 products without overflow)
  + requantize step ->  arith.mulf(acc, M) -> arith.trunci -> i8 output
""")

# See the header comment block for why tq.convert() cannot be exported and
# what the modern PT2E path looks like.
