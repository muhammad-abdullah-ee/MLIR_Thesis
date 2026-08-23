# scripts/01_quant_math.py
# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — The math of quantization from scratch.
#
# Quantization maps a floating-point range [min, max] onto integers [qmin, qmax].
# Two numbers fully describe the mapping:
#   scale      (float) — the size of one integer step in float units
#   zero_point (int)   — which integer value represents 0.0
#
# Forward:   q = round(x / scale) + zero_point      (float → int)
# Inverse:   x̂ = (q - zero_point) * scale           (int → float)
#
# The reconstruction error |x - x̂| is bounded by 0.5 * scale (rounding error).
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np

def compute_scale_zp(x_min: float, x_max: float,
                     qmin: int = -128, qmax: int = 127):
    """
    Compute the (scale, zero_point) pair for asymmetric int8 quantization.

    The formula ensures:
      - x_min maps to qmin
      - x_max maps to qmax
      - 0.0 maps to an exact integer (zero_point)
    """
    scale = (x_max - x_min) / (qmax - qmin)          # float range / int range
    zero_point = round(qmin - x_min / scale)           # shift so 0.0 is exact
    zero_point = int(np.clip(zero_point, qmin, qmax))  # clamp to valid range
    return scale, zero_point


def quantize(x: np.ndarray, scale: float, zp: int,
             qmin: int = -128, qmax: int = 127) -> np.ndarray:
    """Float → int8.  Clamps out-of-range values."""
    q = np.round(x / scale + zp).astype(np.int32)
    return np.clip(q, qmin, qmax).astype(np.int8)


def dequantize(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    """int8 → float (approximate reconstruction)."""
    return (q.astype(np.float32) - zp) * scale


# ── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(0)
    x = np.array([-1.5, -0.8, 0.0, 0.3, 1.2, 2.0], dtype=np.float32)
    print("Original float values:", x)

    # --- Asymmetric int8 (typical for activations) ---------------------------
    scale, zp = compute_scale_zp(x.min(), x.max())
    print(f"\n[Asymmetric int8]  scale={scale:.5f}  zero_point={zp}")

    q = quantize(x, scale, zp)
    print("Quantized  (int8):", q)

    x_hat = dequantize(q, scale, zp)
    print("Dequantized (f32):", np.round(x_hat, 4))
    print("Error:            ", np.round(np.abs(x - x_hat), 5))

    # --- Symmetric int8 (typical for weights) --------------------------------
    # zero_point is always 0; scale is chosen so abs_max maps to 127.
    abs_max = np.abs(x).max()
    scale_sym = abs_max / 127.0
    zp_sym = 0
    print(f"\n[Symmetric int8]   scale={scale_sym:.5f}  zero_point={zp_sym}")

    q_sym   = np.clip(np.round(x / scale_sym), -128, 127).astype(np.int8)
    x_hat_s = q_sym.astype(np.float32) * scale_sym
    print("Quantized  (int8):", q_sym)
    print("Dequantized (f32):", np.round(x_hat_s, 4))
    print("Error:            ", np.round(np.abs(x - x_hat_s), 5))

    # --- What int8 buys you --------------------------------------------------
    print("\n[Storage comparison]")
    print(f"  float32: {x.nbytes} bytes  →  int8: {q.nbytes} bytes  (4x smaller)")
    print(f"  Max representable error: ±{scale/2:.5f} (= scale/2)")
