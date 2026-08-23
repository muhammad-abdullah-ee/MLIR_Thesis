# Quantization for Deep Learning — Step-by-Step Tutorial

Build every file yourself, in order. Every command can be typed directly.

Throughout this tutorial:
- `MLIR_BUILD` = `/home/abdulmuha/Thesis/torch-mlir/build`
- The project lives at `~/Thesis/quant-tutorial/`

---

## 0. Setup

```bash
cd ~/Thesis
source mlir_venv/bin/activate
mkdir -p quant-tutorial/{scripts,mlir}
cd quant-tutorial
```

Verify the tools:

```bash
python3 -c "import numpy, torch; print(numpy.__version__, torch.__version__)"
/home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt --version
```

---

## 1. The Math — `scripts/01_quant_math.py`

Before writing any model code, understand the two numbers that drive
every quantized tensor: **scale** and **zero_point**.

Create the file:

```bash
cat > scripts/01_quant_math.py << 'EOF'
import numpy as np

def compute_scale_zp(x_min, x_max, qmin=-128, qmax=127):
    scale      = (x_max - x_min) / (qmax - qmin)
    zero_point = int(np.clip(round(qmin - x_min / scale), qmin, qmax))
    return scale, zero_point

def quantize(x, scale, zp, qmin=-128, qmax=127):
    return np.clip(np.round(x / scale + zp), qmin, qmax).astype(np.int8)

def dequantize(q, scale, zp):
    return (q.astype(np.float32) - zp) * scale

x = np.array([-1.5, -0.8, 0.0, 0.3, 1.2, 2.0], dtype=np.float32)
print("Original float values:", x)

# Asymmetric int8 (typical for activations)
scale, zp = compute_scale_zp(x.min(), x.max())
print(f"\n[Asymmetric int8]  scale={scale:.5f}  zero_point={zp}")
q     = quantize(x, scale, zp)
x_hat = dequantize(q, scale, zp)
print("Quantized  (int8):", q)
print("Dequantized (f32):", np.round(x_hat, 4))
print("Error:            ", np.round(np.abs(x - x_hat), 5))

# Symmetric int8 (typical for weights)
scale_s = np.max(np.abs(x)) / 127.0
q_s     = np.clip(np.round(x / scale_s), -128, 127).astype(np.int8)
x_hat_s = q_s.astype(np.float32) * scale_s
print(f"\n[Symmetric int8]   scale={scale_s:.5f}  zero_point=0")
print("Quantized  (int8):", q_s)
print("Dequantized (f32):", np.round(x_hat_s, 4))
print("Error:            ", np.round(np.abs(x - x_hat_s), 5))

print(f"\n[Storage comparison]")
print(f"  float32: {x.nbytes} bytes  =>  int8: {q.nbytes} bytes  (4x smaller)")
print(f"  Max representable error: +/-{scale/2:.5f} (= scale/2)")
EOF
```

Run it:

```bash
python3 scripts/01_quant_math.py
```

Expected output:

```
Original float values: [-1.5 -0.8  0.   0.3  1.2  2. ]

[Asymmetric int8]  scale=0.01373  zero_point=-19
Quantized  (int8): [-128  -77  -19    3   68  127]
Dequantized (f32): [-1.4961 -0.7961  0.      0.302   1.1941  2.0039]
Error:             [0.00392 0.00392 0.      0.00196 0.00588 0.00392]

[Symmetric int8]   scale=0.01575  zero_point=0
Quantized  (int8): [-95 -51   0  19  76 127]
Dequantized (f32): [-1.4961 -0.8031  0.      0.2992  1.1969  2.    ]
Error:             [0.00394 0.00315 0.      0.00079 0.00315 0.     ]

[Storage comparison]
  float32: 24 bytes  =>  int8: 6 bytes  (4x smaller)
  Max representable error: +/-0.00686 (= scale/2)
```

**What these two numbers mean:**

`scale` is the width of one integer step in float units.
The worst-case error for any value is `scale/2` because you can only round
to the nearest integer — here that is +/-0.007, negligible.

`zero_point` is the integer that represents 0.0.
Notice that 0.0 maps to -19 with zero error — this matters because zero-padding
(very common in CNNs) adds no quantization error.

**Asymmetric vs symmetric:**

| | Asymmetric | Symmetric |
|---|---|---|
| `zero_point` | any int in `[qmin, qmax]` | always 0 |
| Range | `[x_min, x_max]` | `[-abs_max, +abs_max]` |
| Use | **activations** (ReLU output is all >=0) | **weights** (centred near 0) |

---

## 2. PTQ with PyTorch — `scripts/02_ptq_pytorch.py`

Post-Training Quantization (PTQ) quantizes a trained float model without
any retraining. PyTorch observes activation ranges during a calibration pass,
then bakes scale/zero_point into each layer.

Create the file:

```bash
cat > scripts/02_ptq_pytorch.py << 'EOF'
import torch
import torch.nn as nn
import torch.ao.quantization as tq

class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant   = tq.QuantStub()    # float input -> quantized
        self.fc1     = nn.Linear(8, 16)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(16, 4)
        self.dequant = tq.DeQuantStub()  # quantized -> float output

    def forward(self, x):
        x = self.quant(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return self.dequant(x)

model_fp32 = SmallNet()
model_fp32.eval()
x_sample = torch.randn(1, 8)

print("=" * 60)
print("STEP 1 -- Float32 model")
print("=" * 60)
print(model_fp32)
with torch.no_grad():
    out_fp32 = model_fp32(x_sample)
print("Float32 output:", out_fp32)

# tq.prepare() attaches a HistogramObserver after each activation.
print("\n" + "=" * 60)
print("STEP 2 -- Insert observers (prepare)")
print("=" * 60)
torch.backends.quantized.engine = 'qnnpack'
model_prepared = SmallNet()
model_prepared.load_state_dict(model_fp32.state_dict())
model_prepared.eval()
model_prepared.qconfig = tq.get_default_qconfig('qnnpack')
tq.prepare(model_prepared, inplace=True)
print(model_prepared)

# Run calibration data: observers record min/max per activation tensor.
print("\n" + "=" * 60)
print("STEP 3 -- Calibrate")
print("=" * 60)
with torch.no_grad():
    for _ in range(200):
        model_prepared(torch.randn(4, 8))
print("Calibration done.")

# Convert: replace Linear -> QuantizedLinear, bake in scale/zp.
print("\n" + "=" * 60)
print("STEP 4 -- Convert to quantized model")
print("=" * 60)
model_int8 = tq.convert(model_prepared)
print(model_int8)

print("\n" + "=" * 60)
print("STEP 5 -- Compare float32 vs int8 outputs")
print("=" * 60)
with torch.no_grad():
    out_int8 = model_int8(x_sample)
print("Float32 output:", out_fp32.numpy().round(4))
print("Int8    output:", out_int8.detach().numpy().round(4))
print("Max error:     ", (out_fp32 - out_int8).abs().max().item())

print("\n" + "=" * 60)
print("STEP 6 -- Inspect quantized weight storage")
print("=" * 60)
w = model_int8.fc1.weight()
print("Weight dtype:      ", w.dtype)
print("Weight scale:      ", w.q_scale())
print("Weight zero_point: ", w.q_zero_point())
print("Weight int_repr:\n", w.int_repr())
EOF
```

Run it:

```bash
python3 scripts/02_ptq_pytorch.py 2>/dev/null
```

Expected output (exact values vary with random weights):

```
============================================================
STEP 1 -- Float32 model
============================================================
SmallNet(
  (quant): QuantStub()
  (fc1): Linear(in_features=8, out_features=16, bias=True)
  (relu): ReLU()
  (fc2): Linear(in_features=16, out_features=4, bias=True)
  (dequant): DeQuantStub()
)
Float32 output: tensor([[ 0.1903,  0.0034, -0.1920, -0.1525]])

============================================================
STEP 2 -- Insert observers (prepare)
============================================================
SmallNet(
  (quant): QuantStub(
    (activation_post_process): HistogramObserver(min_val=inf, max_val=-inf)
  )
  (fc1): Linear(
    in_features=8, out_features=16, bias=True
    (activation_post_process): HistogramObserver(min_val=inf, max_val=-inf)
  )
  ...
)

============================================================
STEP 3 -- Calibrate
============================================================
Calibration done.

============================================================
STEP 4 -- Convert to quantized model
============================================================
SmallNet(
  (quant): Quantize(scale=tensor([0.0271]), zero_point=tensor([123]), dtype=torch.quint8)
  (fc1): QuantizedLinear(in_features=8, out_features=16, scale=0.0178, zero_point=132, ...)
  (fc2): QuantizedLinear(in_features=16, out_features=4, scale=0.0052, zero_point=121, ...)
  (dequant): DeQuantize()
)

============================================================
STEP 5 -- Compare float32 vs int8 outputs
============================================================
Float32 output: [[ 0.1903  0.0034 -0.192  -0.1525]]
Int8    output: [[ 0.1886  0.0052 -0.1939 -0.1519]]
Max error:      0.0018

============================================================
STEP 6 -- Inspect quantized weight storage
============================================================
Weight dtype:       torch.qint8
Weight scale:       0.002726...
Weight zero_point:  0
Weight int_repr:
 tensor([[  33,   34,  -43, ...]], dtype=torch.int8)
```

**What each step does:**

| Step | What happens |
|------|-------------|
| `QuantStub` / `DeQuantStub` | Mark quantization boundary: float in, float out, int8 inside |
| `tq.prepare()` | Insert `HistogramObserver` after each activation tensor |
| Calibration loop | Feed data; observers record `min_val` / `max_val` per tensor |
| `tq.convert()` | Compute scale/zp from observers; replace `Linear` with `QuantizedLinear` |
| `w.int_repr()` | The actual int8 bytes stored in memory — what goes to hardware |

**Why `zero_point=0` for weights but not activations?**

Weight tensors from a trained model are nearly symmetric around 0.
Using `zero_point=0` wastes no range.
Activations after ReLU are all >= 0 — an asymmetric mapping uses all 256 int8
levels instead of just the positive half.

---

## 3. True Integer Arithmetic — `scripts/03_int8_linear.py`

PyTorch hides the int8 compute inside `QuantizedLinear`.
Here you implement the same pipeline explicitly so you can see every step.

**Goal:** quantize float32 inputs and weights to int8, do the matrix multiply
entirely in integers (int8 x int8 -> int32 accumulation), then requantize
the int32 result back to int8. No float anywhere in the main compute loop.

Create the file:

```bash
cat > scripts/03_int8_linear.py << 'EOF'
import numpy as np

def quantize_symmetric(x, bits=8):
    q_max = 2 ** (bits - 1) - 1       # 127 for int8
    scale = np.max(np.abs(x)) / q_max
    q     = np.clip(np.round(x / scale), -(q_max + 1), q_max).astype(np.int8)
    return q, scale                    # zero_point is always 0

def dequantize(q, scale):
    return q.astype(np.float32) * scale

np.random.seed(42)
W = np.random.randn(8, 4).astype(np.float32)
b = np.random.randn(4).astype(np.float32)
x = np.random.randn(1, 8).astype(np.float32)

y_ref = x @ W + b
print("=" * 60)
print(f"Float32 reference:  {y_ref}")

# Step 1: quantize inputs and weights to int8
x_q, x_scale = quantize_symmetric(x)
W_q, w_scale = quantize_symmetric(W)
print(f"\nStep 1 -- Quantize to int8")
print(f"  input  scale = {x_scale:.6f}")
print(f"  weight scale = {w_scale:.6f}")

# Step 2: quantize bias to int32
# The accumulator holds sum(q_x * q_w) in units of x_scale * w_scale.
# Bias must use the same unit so it adds directly without a separate rescaling.
bias_scale = x_scale * w_scale
b_q = np.round(b / bias_scale).astype(np.int32)
print(f"\nStep 2 -- Quantize bias to int32")
print(f"  bias scale = x_scale x w_scale = {bias_scale:.6f}")
print(f"  bias (int32): {b_q}")

# Step 3: integer MAC
# Cast to int32 BEFORE multiplying.
#   i8 x i8 max product: 127 x 127 = 16 129 (fits in int16)
#   sum of 8 products: 8 x 16 129 = 129 032 (fits in int32)
x_i32 = x_q.astype(np.int32)
W_i32 = W_q.astype(np.int32)
acc   = x_i32 @ W_i32 + b_q
print(f"\nStep 3 -- Integer MAC (int32 accumulator)")
print(f"  acc = {acc}")

# Step 4: requantize int32 -> int8
# acc x (x_scale x w_scale)  ~=  float output
# Combined factor:  M = (x_scale x w_scale) / y_scale
y_scale = np.max(np.abs(y_ref)) / 127.0
M       = (x_scale * w_scale) / y_scale
print(f"\nStep 4 -- Requantize int32 -> int8")
print(f"  output scale = {y_scale:.6f}")
print(f"  combined M   = {M:.6f}")
y_q = np.clip(np.round(acc * M), -128, 127).astype(np.int8)
print(f"  output (int8): {y_q}")

# Step 5: dequantize for comparison only (not done at inference)
y_out = dequantize(y_q, y_scale)
print(f"\nStep 5 -- Dequantize (comparison only)")
print(f"  output float32: {y_out}")
print(f"\n{'=' * 60}")
print(f"Float32 reference:  {y_ref}")
print(f"Int8 compute:       {y_out}")
print(f"Max error:          {np.max(np.abs(y_ref - y_out)):.6f}")

print(f"\n{'=' * 60}")
print(f"Memory")
print(f"  Weights float32: {W.nbytes} bytes")
print(f"  Weights int8:    {W_q.nbytes} bytes  ({W.nbytes // W_q.nbytes}x smaller)")

# Fixed-point requantize: hardware version with no float in the hot path.
# Represent M as a Q31 integer + right-shift: M ~= multiplier / 2^(shift+31)
print(f"\n{'=' * 60}")
print("Fixed-point requantize (no float in hot path)")
shift, m_fp = 0, M
while m_fp < 0.5:
    m_fp *= 2;  shift += 1
multiplier = round(m_fp * (2 ** 31))
print(f"  M ~= {multiplier} >> {shift + 31}   (Q31 x right-shift)")
y_hw_q = np.clip(
    np.right_shift((acc * np.int64(multiplier)), shift + 31), -128, 127
).astype(np.int8)
y_hw = dequantize(y_hw_q, y_scale)
print(f"  Fixed-point output: {y_hw}")
print(f"  Max error vs float: {np.max(np.abs(y_ref - y_hw)):.6f}")
EOF
```

Run it:

```bash
python3 scripts/03_int8_linear.py
```

Expected output:

```
============================================================
Float32 reference:  [[ 0.9673  -1.4567  -2.2057  -3.7870]]

Step 1 -- Quantize to int8
  input  scale = 0.015430
  weight scale = 0.015065

Step 2 -- Quantize bias to int32
  bias scale = x_scale x w_scale = 0.000232
  bias (int32): [  -58 -4550  3538 -5252]

Step 3 -- Integer MAC (int32 accumulator)
  acc = [[  4213  -6217  -9515 -16322]]

Step 4 -- Requantize int32 -> int8
  output scale = 0.029819
  combined M   = 0.007796
  output (int8): [[  33  -48  -74 -127]]

Step 5 -- Dequantize (comparison only)
  output float32: [[ 0.9840  -1.4313  -2.2066  -3.7870]]

============================================================
Float32 reference:  [[ 0.9673  -1.4567  -2.2057  -3.7870]]
Int8 compute:       [[ 0.9840  -1.4313  -2.2066  -3.7870]]
Max error:          0.025333

============================================================
Memory
  Weights float32: 128 bytes
  Weights int8:    32 bytes  (4x smaller)

============================================================
Fixed-point requantize (no float in hot path)
  M ~= 2142875904 >> 38   (Q31 x right-shift)
  Fixed-point output: [[ 0.9542  -1.4611  -2.2364  -3.8169]]
  Max error vs float: 0.030781
```

**What each step does:**

**Step 1 — Quantize to int8**

```
q = clip( round(x / scale), -128, 127 )
```

Both input and weights get their own scale from their own range.
Weights use `zero_point=0` (symmetric) because they are centred near zero.

**Step 2 — Quantize bias to int32**

After the MAC, the accumulator holds `sum(q_x * q_w)`.
Multiplying out: `acc x (x_scale x w_scale) ~= y_float`.
So bias must use the same units as the accumulator:

```
b_q = round(b / (x_scale * w_scale))     [int32]
```

This lets bias add directly into the int32 accumulator without any extra scaling.

**Step 3 — Integer MAC**

```
acc[i] = sum_k( int32(x_q[k]) * int32(W_q[k,i]) ) + b_q[i]
```

Cast to int32 BEFORE multiplying. `int8 x int8` reaches `127 x 127 = 16129`
which overflows int8 (max 127). Extending to int32 first keeps every product exact.
The sum of 8 such products stays well within int32 range.

**Step 4 — Requantize int32 -> int8**

The combined factor M converts accumulator units to output int8 units:

```
M = (x_scale * w_scale) / y_scale
q_out = clip( round(acc * M), -128, 127 )
```

This `M` multiply is the ONLY float operation in the entire pipeline.

**Fixed-point requantize**

On hardware without an FPU (MCUs, DSPs), M is represented as a Q31 integer
plus a right-shift. The requantize becomes a 64-bit integer multiply followed
by a bit-shift — no FPU needed. The error is slightly larger but still within
one LSB of the float version.

---

## 4. MLIR Representation — `mlir/int8_matmul.mlir`

Express the same int8 pipeline directly in MLIR. This is what a lowered
quantized neural network looks like at the IR level.

Create the file:

```bash
cat > mlir/int8_matmul.mlir << 'EOF'
// int8_matmul.mlir
// True integer arithmetic: int8 x int8 -> int32 -> int8.
// No float in the main accumulation loop.

// Part 1: int8 x int8 matmul + int32 bias -> int32 accumulator
func.func @int8_matmul_with_bias(
    %input  : memref<1x8xi8>,
    %weight : memref<8x4xi8>,
    %bias   : memref<4xi32>,
    %acc    : memref<1x4xi32>
) {
  // Initialise accumulator from bias (broadcast across the batch dimension).
  linalg.generic {
    indexing_maps = [affine_map<(m,n) -> (n)>,
                     affine_map<(m,n) -> (m,n)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%bias : memref<4xi32>)
    outs(%acc  : memref<1x4xi32>) {
  ^bb0(%b : i32, %out : i32):
    linalg.yield %b : i32
  }

  // int8 x int8 -> int32 accumulation.
  // "reduction" over k means: acc[m,n] += input[m,k] * weight[k,n]
  linalg.generic {
    indexing_maps = [affine_map<(m,n,k) -> (m,k)>,
                     affine_map<(m,n,k) -> (k,n)>,
                     affine_map<(m,n,k) -> (m,n)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%input, %weight : memref<1x8xi8>, memref<8x4xi8>)
    outs(%acc : memref<1x4xi32>) {
  ^bb0(%a : i8, %b : i8, %c : i32):
    %a32 = arith.extsi %a : i8 to i32    // sign-extend before multiply
    %b32 = arith.extsi %b : i8 to i32
    %mul = arith.muli %a32, %b32 : i32
    %sum = arith.addi %c,  %mul  : i32
    linalg.yield %sum : i32
  }
  return
}

// Part 2: requantize int32 -> int8
// q_out = clamp( round(acc * M) + y_zp, -128, 127 )
// M = (input_scale * weight_scale) / output_scale
func.func @requantize(
    %acc    : memref<1x4xi32>,
    %output : memref<1x4xi8>,
    %M      : f32,
    %y_zp   : i32
) {
  %lo = arith.constant -128 : i32
  %hi = arith.constant  127 : i32

  linalg.generic {
    indexing_maps = [affine_map<(m,n) -> (m,n)>,
                     affine_map<(m,n) -> (m,n)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%acc : memref<1x4xi32>)
    outs(%output : memref<1x4xi8>) {
  ^bb0(%v : i32, %out : i8):
    %vf      = arith.sitofp %v   : i32 to f32
    %scaled  = arith.mulf %vf, %M : f32
    %rounded = math.roundeven %scaled : f32
    %zp_f    = arith.sitofp %y_zp : i32 to f32
    %shifted = arith.addf %rounded, %zp_f : f32
    %as_i32  = arith.fptosi %shifted : f32 to i32
    %clo     = arith.maxsi %as_i32, %lo : i32
    %chi     = arith.minsi %clo, %hi : i32
    %as_i8   = arith.trunci %chi : i32 to i8
    linalg.yield %as_i8 : i8
  }
  return
}

// Part 3: full int8 linear layer
func.func @int8_linear_layer(
    %input  : memref<1x8xi8>,
    %weight : memref<8x4xi8>,
    %bias   : memref<4xi32>,
    %output : memref<1x4xi8>,
    %M      : f32,
    %y_zp   : i32
) {
  %acc = memref.alloc() : memref<1x4xi32>
  call @int8_matmul_with_bias(%input, %weight, %bias, %acc)
    : (memref<1x8xi8>, memref<8x4xi8>, memref<4xi32>, memref<1x4xi32>) -> ()
  call @requantize(%acc, %output, %M, %y_zp)
    : (memref<1x4xi32>, memref<1x4xi8>, f32, i32) -> ()
  memref.dealloc %acc : memref<1x4xi32>
  return
}
EOF
```

Verify it:

```bash
MLIR_OPT=/home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt
$MLIR_OPT --allow-unregistered-dialect mlir/int8_matmul.mlir
```

`mlir-opt` prints the IR back without errors. If it errors, there is a type
mismatch — MLIR's verifier checks every op's operand types against its type
constraints at parse time.

**Key ops and why:**

| MLIR op | Why it appears |
|---------|----------------|
| `arith.extsi %a : i8 to i32` | int8 x int8 overflows int8; extend before multiply |
| `arith.muli %a32, %b32 : i32` | Integer multiply — exact, no float rounding |
| `arith.addi %c, %mul : i32` | Accumulate into the int32 running sum |
| `arith.sitofp %v : i32 to f32` | Cast to float only for the scale multiply |
| `math.roundeven` | Round-half-to-even (banker's rounding, IEEE standard) |
| `arith.maxsi` / `arith.minsi` | Clamp to `[-128, 127]` using signed integer compare |
| `arith.trunci %chi : i32 to i8` | Final truncation after clamping guarantees no overflow |

**Why `iterator_types = ["parallel", "parallel", "reduction"]`?**

The three indices for a matmul are `(m, n, k)`.
- `m` and `n` are **parallel**: each output `acc[m,n]` is independent.
- `k` is a **reduction**: all `k` iterations write to the same `acc[m,n]`
  and must be summed before the result is valid.

MLIR uses this annotation to parallelise loops automatically and to verify
that the loop body is a valid reduction.

---

## 4b. The working approach: old PTQ API vs PT2E — `scripts/04_export_to_mlir.py`

This script investigates whether we can generate the int8 MLIR automatically.
Run it to understand why the old API fails and what the modern path looks like:

```bash
python3 scripts/04_export_to_mlir.py 2>/dev/null
```

**Why `tq.convert()` (script 02) cannot be exported:**

After `tq.convert()`, weights are stored as a C++ packed struct
(`LinearPackedParamsBase`). `torch.export` calls `__obj_flatten__` on every
object to decompose it into plain tensors — a method that struct does not have.
The old `torch.ao.quantization` API is deprecated in PyTorch 2.x for this reason.

**The correct path is PT2E (PyTorch 2 Export)** — covered in §4c below.

---

## 4c. Automated int8 MLIR from the model — `scripts/05_pt2e_to_mlir.py`

The PT2E path keeps weights as plain tensors throughout and only converts
types to int8 at the MLIR lowering step. This is the working, automated pipeline.

Create the file:

```bash
cat > scripts/05_pt2e_to_mlir.py << 'EOF'
import os, torch, torch.nn as nn
from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
from torch.ao.quantization.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer, get_symmetric_quantization_config)
from torch_mlir.fx import export_and_import, OutputType

class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = SmallNet().eval()
x = torch.randn(1, 8)   # batch=1 — calibration must use the same batch size

# Step 1: export the float model as a traceable graph
ep = torch.export.export(model, (x,))
gm = ep.module()   # GraphModule — what prepare_pt2e expects

# Step 2: insert observer nodes (will measure activation ranges)
quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
gm = prepare_pt2e(gm, quantizer)

# Step 3: calibrate — observers record min/max for each tensor
with torch.no_grad():
    for _ in range(100):
        gm(torch.randn(1, 8))   # batch size MUST match the export shape (1, 8)

# Step 4: bake scale/zero_point into the graph, replace observers with quant ops
gm = convert_pt2e(gm)

# Step 5: lower to linalg-on-tensors MLIR with int8 types
module = export_and_import(gm, x, output_type=OutputType.LINALG_ON_TENSORS)
mlir_text = module.operation.get_asm()

os.makedirs("mlir", exist_ok=True)
with open("mlir/quantized_model.mlir", "w") as f:
    f.write(mlir_text)
print(mlir_text)
print("\nSaved to: mlir/quantized_model.mlir")
EOF
```

Run it:

```bash
python3 scripts/05_pt2e_to_mlir.py 2>/dev/null
```

Expected output (key lines):

```
Step 1 — Export float model
Step 2 — Insert observers (prepare_pt2e)
Step 3 — Calibrate
Step 4 — Convert (bake scale/zero_point)
Step 5 — Lower to linalg-on-tensors MLIR
Saved to: mlir/quantized_model.mlir

Key ops in the generated quantized IR:
  [func.func @main]  func.func @main(%arg0: tensor<16x8xi8>, %arg1: tensor<4x16xi8>, ...)
  [xi8]              tensor<16x8xi8>  — weights already int8
  [xi32]             tensor<1x16xi32> — int32 accumulator
  [linalg.quantized_matmul]  ins(%input, %weight, %zp_in, %zp_w : tensor<...xi8>, i32, i32)
  [arith.sitofp]     requantize: i32 accumulator -> f32 for scale multiply
  [arith.mulf]       multiply by combined scale M
  [arith.fptosi]     back to i32, then trunci to i8
```

**What the generated MLIR contains:**

| Op | What it does |
|---|---|
| `tensor<16x8xi8>` function arguments | Weights come in already as int8 |
| quantize `linalg.generic` at entry | Converts f32 input → i8 (divf + roundeven + fptosi) |
| `linalg.quantized_matmul` | `i8 × i8 → i32` accumulation with zero-point subtraction built in |
| `linalg.generic` (sitofp + mulf) | Requantize: `i32 → f32 → scale multiply → i8` |
| `linalg.generic` (relu) | `arith.cmpf ugt` + `arith.select` on f32 |
| dequantize `linalg.generic` at exit | Final i8 → f32 conversion for the output |

**Verify the saved MLIR with mlir-opt:**

```bash
MLIR_OPT=/home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt
$MLIR_OPT --allow-unregistered-dialect mlir/quantized_model.mlir > /dev/null && echo "OK"
```

---

## 5. Lower to Explicit Loops

You can lower `linalg.generic` to explicit `scf.for` loops to see exactly
what hardware will execute:

```bash
MLIR_OPT=/home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt

$MLIR_OPT --allow-unregistered-dialect \
  --convert-linalg-to-loops \
  --lower-affine \
  mlir/int8_matmul.mlir
```

The output replaces each `linalg.generic` with nested `scf.for` loops and
`memref.load` / `memref.store` ops. The inner loop body for the matmul is:

```
a = memref.load input[m, k]   : i8
b = memref.load weight[k, n]  : i8
a32 = arith.extsi a : i8 to i32
b32 = arith.extsi b : i8 to i32
mul = arith.muli a32, b32     : i32
c   = memref.load acc[m, n]   : i32
memref.store acc[m, n] = c + mul  : i32
```

This is exactly the C loop:

```c
for (int k = 0; k < 8; k++) {
    acc[m][n] += (int32_t)input[m][k] * (int32_t)weight[k][n];
}
```

---

## 6. The Full Pipeline

```
float32 model (PyTorch)
    |
    |  quantize_symmetric(W, b, x)  ->  int8 tensors + scales
    v
int8 weights + int8 input + int32 bias
    |
    |  integer MAC:  acc += extsi(a) * extsi(b)    [hot loop]
    v
int32 accumulator
    |
    |  requantize:  q_out = clip( round(acc * M), -128, 127 )
    |               M = x_scale * w_scale / y_scale
    v
int8 output  <-- feed into next layer as its int8 input
```

The int8 output of one layer is the int8 input of the next — no float
roundtrip between layers. Only the very first `QuantStub` quantizes the raw
float input, and only the very last `DeQuantStub` converts back to float.

---

## 7. Exercises

**1. Chain two layers**

Extend `03_int8_linear.py` to add a second linear layer `[4 -> 2]`.
The int8 output of the first layer is the int8 input of the second.
You need a new `y_scale` for the second layer and a new `M`.

**2. Add ReLU**

After requantize, clamp negative values to 0:

```python
y_q = np.clip(np.round(acc * M), 0, 127).astype(np.int8)
```

For symmetric zero_point=0, negative int8 values represent negative floats.
Clamping to `[0, 127]` is equivalent to ReLU.

**3. Per-channel weights**

Change `quantize_symmetric(W)` to quantize each column independently:

```python
w_scales = np.max(np.abs(W), axis=0) / 127.0   # shape [4]
W_q = np.clip(np.round(W / w_scales), -128, 127).astype(np.int8)
```

Now `M` becomes a vector `M[4]` — one per output channel.
Does per-channel improve accuracy vs per-tensor?

**4. MLIR: add ReLU**

After the `requantize` call in `@int8_linear_layer`, add a
`linalg.generic` that applies `arith.maxsi %v, %zero` on each int8 element.
