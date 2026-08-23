# scripts/02_ptq_pytorch.py
# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Post-Training Quantization (PTQ) in PyTorch.
#
# PTQ workflow:
#   1. Train a float32 model normally.
#   2. Insert "observers" that watch activation ranges during calibration.
#   3. Run a small calibration dataset through the model.
#   4. Convert: replace float ops with quantized ops using the observed ranges.
#
# No retraining is needed.  Accuracy may drop slightly for very sensitive models.
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.ao.quantization as tq

# ── 1. Define a simple float32 model ─────────────────────────────────────────

class SmallNet(nn.Module):
    """Two linear layers with ReLU — simple enough to inspect every step."""
    def __init__(self):
        super().__init__()
        # QuantStub converts float input → quantized tensor at entry
        self.quant   = tq.QuantStub()
        self.fc1     = nn.Linear(8, 16)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(16, 4)
        # DeQuantStub converts quantized tensor → float at exit
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.dequant(x)
        return x

model_fp32 = SmallNet()
model_fp32.eval()

print("=" * 60)
print("STEP 1 — Float32 model")
print("=" * 60)
print(model_fp32)
x_sample = torch.randn(1, 8)
with torch.no_grad():
    out_fp32 = model_fp32(x_sample)
print("Float32 output:", out_fp32)

# ── 2. Insert observers ───────────────────────────────────────────────────────
# qconfig tells PyTorch which observer to use for activations and weights.
# 'qnnpack' is the backend for ARM (mobile/embedded).
# 'x86'     is the backend for Intel.

print("\n" + "=" * 60)
print("STEP 2 — Insert observers (prepare)")
print("=" * 60)

torch.backends.quantized.engine = 'qnnpack'
model_prepared = SmallNet()
model_prepared.load_state_dict(model_fp32.state_dict())
model_prepared.eval()
model_prepared.qconfig = tq.get_default_qconfig('qnnpack')

tq.prepare(model_prepared, inplace=True)
print(model_prepared)
# You can see MinMaxObserver inserted before/after each layer.

# ── 3. Calibrate ──────────────────────────────────────────────────────────────
# Run representative data through the model.
# Observers record the min/max of every activation tensor.
# More data → more accurate scale/zero_point estimates.

print("\n" + "=" * 60)
print("STEP 3 — Calibrate (run representative data)")
print("=" * 60)

with torch.no_grad():
    for i in range(200):
        model_prepared(torch.randn(4, 8))   # batch of 4, 200 iterations

print("Calibration done.")

# Inspect what the observers recorded:
print("fc1 weight observer scale:",
      model_prepared.fc1.weight_fake_quant.scale
      if hasattr(model_prepared.fc1, 'weight_fake_quant')
      else "see observer state")

# ── 4. Convert ────────────────────────────────────────────────────────────────
# Replace float layers with quantized equivalents.
# Observers are removed; scale/zero_point are baked in.

print("\n" + "=" * 60)
print("STEP 4 — Convert to quantized model")
print("=" * 60)

model_int8 = tq.convert(model_prepared)
print(model_int8)

# The Linear layers are now QuantizedLinear.
# Weights are stored as int8; activations are computed as int8.

# ── 5. Compare outputs ────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 5 — Compare float32 vs int8 outputs")
print("=" * 60)

with torch.no_grad():
    out_int8 = model_int8(x_sample)

print("Float32 output:", out_fp32.numpy().round(4))
print("Int8    output:", out_int8.detach().numpy().round(4))
print("Max error:     ", (out_fp32 - out_int8).abs().max().item())

# ── 6. Inspect the quantized weights ─────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 6 — Inspect quantized weight storage")
print("=" * 60)

w = model_int8.fc1.weight()           # returns a quantized tensor
print("Weight dtype:      ", w.dtype)
print("Weight scale:      ", w.q_scale())
print("Weight zero_point: ", w.q_zero_point())
print("Weight int_repr:\n", w.int_repr())   # the raw int8 values
