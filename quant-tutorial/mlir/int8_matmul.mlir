// =============================================================================
// THE BIG PICTURE — what this file is and how it fits in the full pipeline
// =============================================================================
//
// PROBLEM STATEMENT
// -----------------
// We have a neural network in PyTorch that runs in float32.
// We want to:
//   (a) Quantize it — store and compute in int8 instead of float32.
//   (b) Represent it in MLIR — write the IR where int8 ops are explicit.
//   (c) Lower it — compile those MLIR ops down to real hardware instructions.
//
// This file is step (b): it shows what the quantized linear layer looks like
// when it is written in MLIR with int8 inputs and int8 outputs.
//
//
// THE FULL JOURNEY  (f32 PyTorch model → int8 MLIR)
// --------------------------------------------------
//
//  [Stage 1]  PyTorch float32 model
//             nn.Linear(8, 4) runs:  output = input @ weight.T + bias
//             Everything is float32.  Weights are plain torch.Tensor.
//
//  [Stage 2]  Decide quantization parameters (scripts/01_quant_math.py)
//             For each tensor, compute a scale and zero_point.
//             These two numbers describe how to map float ↔ int8:
//               scale     = max_abs_value / 127.0
//               q = clip( round(x / scale), -128, 127 )
//
//  [Stage 3]  Express the same computation with integer types
//             Instead of:  output[f32] = input[f32] × weight[f32]
//             We write:    output[i8]  = requantize( input[i8] ×ₐcc weight[i8] )
//             The accumulation (the "×ₐcc") uses int32, not int8,
//             because int8 × int8 can produce values up to 127×127 = 16129
//             which does not fit in int8.
//             THIS FILE shows Stage 3 in MLIR syntax.
//
//  [Stage 4]  Compile to hardware (mlir-opt passes)
//             --convert-linalg-to-loops turns linalg.generic into scf.for loops.
//             --convert-to-llvm turns those into LLVM IR.
//             The hardware then executes integer multiply-accumulate instructions.
//
//
// WHY THE COMPUTATION LOOKS MORE COMPLEX THAN SIMPLE MULTIPLY
// ------------------------------------------------------------
//
//  Float version (one line in Python):
//    result = a * b      ← hardware FMUL instruction, done.
//
//  Int8 version (what you see in this file):
//    a32  = arith.extsi a : i8 to i32     ← sign-extend to 32 bits (prevents overflow)
//    b32  = arith.extsi b : i8 to i32
//    prod = arith.muli a32, b32 : i32     ← 32-bit integer multiply
//    acc  = arith.addi acc, prod : i32    ← accumulate (repeated for every k)
//    -- after all k products --
//    vf   = arith.sitofp acc : i32 to f32 ← cast to float ONLY for the scale step
//    vf   = arith.mulf vf, M : f32        ← multiply by M = (x_scale*w_scale)/y_scale
//    vi   = arith.fptosi vf : f32 to i32  ← back to int
//    vi   = arith.maxsi vi, -128          ← clamp low
//    vi   = arith.minsi vi,  127          ← clamp high
//    i8   = arith.trunci vi : i32 to i8   ← final int8 output
//
//  The extra ops exist for three reasons:
//    1. Overflow prevention:  i8×i8 needs i32 to hold the product safely.
//    2. Rescaling:            the accumulator is in units of (x_scale*w_scale);
//                             M converts it to y_scale units in one multiply.
//    3. Clamping:             valid int8 range is [-128, 127]; we must enforce it.
//
//  The float multiply (M) appears once per OUTPUT element, not once per MAC.
//  The hot loop (extsi+muli+addi) is pure integer.
//
//
// HOW TO GENERATE THIS AUTOMATICALLY (instead of writing by hand)
// ---------------------------------------------------------------
//  The automated path is shown in scripts/04_export_to_mlir.py.
//  Short answer:
//    - Old way (tq.convert): CANNOT be exported. PyTorch packs weights into
//      a C++ struct (LinearPackedParamsBase) that torch.export cannot trace.
//    - Modern way (PT2E + torchao): export float model → apply quantization
//      passes inside MLIR → get this exact IR automatically.
//      See 04_export_to_mlir.py for the full explanation of why and how.
//
//
// RUN THIS FILE
// -------------
//   /home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt \
//     --allow-unregistered-dialect \
//     mlir/int8_matmul.mlir
//
//   Lower to explicit loops:
//   /home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt \
//     --allow-unregistered-dialect \
//     --convert-linalg-to-loops --lower-affine \
//     mlir/int8_matmul.mlir
// =============================================================================

// ── Step 1 + 2: int8 × int8 + int32 bias → int32 accumulator ─────────────────
//
// Shapes:  input  [1 × 8] int8
//          weight [8 × 4] int8
//          bias   [4]     int32   (quantized with scale = x_scale × w_scale)
//          acc    [1 × 4] int32   (output — raw before requantize)
func.func @int8_matmul_with_bias(
    %input  : memref<1x8xi8>,
    %weight : memref<8x4xi8>,
    %bias   : memref<4xi32>,
    %acc    : memref<1x4xi32>
) {
  // Initialise accumulator from bias (bias is broadcast across the M dimension)
  linalg.generic {
    indexing_maps = [affine_map<(m,n) -> (n)>,     // bias  — broadcast
                     affine_map<(m,n) -> (m,n)>],  // acc   — full 2-D
    iterator_types = ["parallel", "parallel"]
  } ins(%bias : memref<4xi32>)
    outs(%acc  : memref<1x4xi32>) {
  ^bb0(%b : i32, %out : i32):
    linalg.yield %b : i32
  }

  // int8 × int8 → int32 accumulation
  //   for each (m, n): acc[m,n] += Σ_k  input[m,k] × weight[k,n]
  //
  // Why extsi before muli:
  //   int8 × int8 can overflow int8 (max 127×127 = 16 129).
  //   Extending to int32 first keeps every product exact.
  linalg.generic {
    indexing_maps = [affine_map<(m,n,k) -> (m,k)>,   // input
                     affine_map<(m,n,k) -> (k,n)>,   // weight
                     affine_map<(m,n,k) -> (m,n)>],  // acc (read-write)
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

// ── Step 3: requantize int32 → int8 ──────────────────────────────────────────
//
// q_out = clamp( round( acc × M ) + y_zp , -128, 127 )
//
// where  M = (input_scale × weight_scale) / output_scale  is the combined
// rescaling factor computed once from the quantization parameters.
//
// The float multiply here is only in the requantize epilogue — not in the
// main accumulation loop.  On real hardware this is replaced by a Q31
// multiply-and-right-shift (see scripts/03_int8_linear.py).
func.func @requantize(
    %acc    : memref<1x4xi32>,
    %output : memref<1x4xi8>,
    %M      : f32,    // combined scale factor
    %y_zp   : i32     // output zero_point (0 for symmetric)
) {
  %lo = arith.constant -128 : i32
  %hi = arith.constant  127 : i32

  linalg.generic {
    indexing_maps = [affine_map<(m,n) -> (m,n)>,  // acc
                     affine_map<(m,n) -> (m,n)>],  // output
    iterator_types = ["parallel", "parallel"]
  } ins(%acc : memref<1x4xi32>)
    outs(%output : memref<1x4xi8>) {
  ^bb0(%v : i32, %out : i8):
    %vf      = arith.sitofp %v   : i32 to f32       // int32 → float
    %scaled  = arith.mulf %vf, %M : f32             // × combined scale M
    %rounded = math.roundeven %scaled : f32         // round to nearest even
    %zp_f    = arith.sitofp %y_zp : i32 to f32
    %shifted = arith.addf %rounded, %zp_f : f32     // + output zero_point
    %as_i32  = arith.fptosi %shifted : f32 to i32
    %clo     = arith.maxsi %as_i32, %lo : i32       // clamp to [-128, 127]
    %chi     = arith.minsi %clo, %hi : i32
    %as_i8   = arith.trunci %chi : i32 to i8
    linalg.yield %as_i8 : i8
  }
  return
}

// ── Full int8 linear layer ────────────────────────────────────────────────────
//
// int8 input → integer MAC (int32) → requantize → int8 output
// No float anywhere in the main computation path.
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
