#!/usr/bin/env python3
"""
03_int8_linear.py — True integer arithmetic for a quantized linear layer.

Pipeline:
  float32 inputs + weights
    → quantize to int8
    → integer MAC (int8 × int8 → int32 accumulation)
    → requantize int32 → int8
    → dequantize int8 → float32 for comparison only
"""
import numpy as np


def quantize_symmetric(x, bits=8):
    """Symmetric quantization: zero_point=0, range centred on 0."""
    q_max   = 2 ** (bits - 1) - 1          # 127 for int8
    scale   = np.max(np.abs(x)) / q_max
    q       = np.clip(np.round(x / scale), -(q_max + 1), q_max).astype(np.int8)
    return q, scale                         # zero_point is always 0


def dequantize(q, scale):
    return q.astype(np.float32) * scale


np.random.seed(42)
W = np.random.randn(8, 4).astype(np.float32)   # weight matrix  [8 × 4]
b = np.random.randn(4).astype(np.float32)       # bias           [4]
x = np.random.randn(1, 8).astype(np.float32)   # one sample     [1 × 8]

y_ref = x @ W + b
print("=" * 60)
print(f"Float32 reference:  {y_ref}")

# ── Step 1: quantize inputs and weights to int8 ───────────────────────────────
x_q, x_scale = quantize_symmetric(x)
W_q, w_scale = quantize_symmetric(W)

print(f"\nStep 1 — Quantize to int8")
print(f"  input  scale = {x_scale:.6f}")
print(f"  weight scale = {w_scale:.6f}")

# ── Step 2: quantize bias to int32 ───────────────────────────────────────────
# Bias scale = x_scale * w_scale so it adds directly into the int32 accumulator.
bias_scale = x_scale * w_scale
b_q = np.round(b / bias_scale).astype(np.int32)

print(f"\nStep 2 — Quantize bias to int32")
print(f"  bias scale = x_scale × w_scale = {bias_scale:.6f}")
print(f"  bias (int32): {b_q}")

# ── Step 3: integer MAC ───────────────────────────────────────────────────────
# Cast to int32 BEFORE multiplying to prevent i8 overflow.
#   max product: 127 × 127 = 16 129 → fits in int16
#   sum of 8:   8 × 16 129 = 129 032 → fits comfortably in int32
x_i32  = x_q.astype(np.int32)
W_i32  = W_q.astype(np.int32)
acc    = x_i32 @ W_i32 + b_q       # int32 accumulator  [1 × 4]

print(f"\nStep 3 — Integer MAC (int32 accumulator)")
print(f"  acc = {acc}")

# ── Step 4: requantize int32 → int8 ──────────────────────────────────────────
# acc × (x_scale × w_scale) ≈ float output
# combined factor  M = (x_scale × w_scale) / y_scale
# q_out = clamp( round(acc × M) , -128, 127 )
y_abs_max = np.max(np.abs(y_ref))
y_scale   = y_abs_max / 127.0
M         = (x_scale * w_scale) / y_scale

print(f"\nStep 4 — Requantize int32 → int8")
print(f"  output scale  = {y_scale:.6f}")
print(f"  combined M    = x_scale × w_scale / y_scale = {M:.6f}")
print(f"  formula: q_out = clamp( round(acc × M), -128, 127 )")

y_q = np.clip(np.round(acc * M), -128, 127).astype(np.int8)
print(f"  output (int8): {y_q}")

# ── Step 5: dequantize for error comparison (not done at inference) ───────────
y_out = dequantize(y_q, y_scale)

print(f"\nStep 5 — Dequantize for comparison (not part of inference)")
print(f"  output float32: {y_out}")

print(f"\n{'=' * 60}")
print(f"Float32 reference:  {y_ref}")
print(f"Int8 compute:       {y_out}")
print(f"Max error:          {np.max(np.abs(y_ref - y_out)):.6f}")

# ── Memory comparison ─────────────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"Memory")
print(f"  Weights float32: {W.nbytes} bytes")
print(f"  Weights int8:    {W_q.nbytes} bytes  ({W.nbytes // W_q.nbytes}× smaller)")
print(f"Compute")
print(f"  Float32: {W.size} FMAs (float multiply-accumulate)")
print(f"  Int8:    {W.size} integer MACs → cheaper, hardware-accelerated on MCUs")

# ── Fixed-point multiply-shift ────────────────────────────────────────────────
# Hardware avoids float in the requantize step.
# Represent M ≈ multiplier / 2^(shift+31) where multiplier is a 32-bit integer.
print(f"\n{'=' * 60}")
print("Fixed-point requantize (hardware-friendly — no float in hot path)")

shift = 0
m_fp  = M
while m_fp < 0.5:    # normalise M into [0.5, 1.0)
    m_fp  *= 2
    shift += 1
multiplier = round(m_fp * (2 ** 31))  # Q31 fixed-point representation

print(f"  M ≈ {multiplier} >> {shift + 31}   (Q31 × right-shift)")
y_hw_q = np.clip(
    np.right_shift((acc * np.int64(multiplier)), shift + 31),
    -128, 127
).astype(np.int8)
y_hw = dequantize(y_hw_q, y_scale)
print(f"  Fixed-point output: {y_hw}")
print(f"  Max error vs float: {np.max(np.abs(y_ref - y_hw)):.6f}")
