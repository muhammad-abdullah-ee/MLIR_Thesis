// mlir/fake_float_pattern.mlir
//
// This file shows the "fake-float" quantization pattern that torch-mlir
// generates for a quantized convolution.
//
// The pattern: int8 input → dequantize (i8→f32) → conv (f32) → requantize (f32→i8)
//
// Run with:
//   /home/abdulmuha/Thesis/torch-mlir/build/bin/mlir-opt \
//     --allow-unregistered-dialect \
//     mlir/fake_float_pattern.mlir

// ── Dequantize: int8 tensor → float32 tensor ─────────────────────────────────
//
// For each element q (int8):
//   f = (q - zero_point) * scale
//
// In linalg.generic body:
//   extsi  : sign-extend i8 → i32
//   subi   : subtract zero_point
//   sitofp : cast int → float
//   mulf   : multiply by scale constant

func.func @dequantize_example(%input:  memref<1x1x4x4xi8>,
                               %output: memref<1x1x4x4xf32>) {
  %zero_point = arith.constant 10 : i32       // input zero_point
  %scale      = arith.constant 0.02 : f32     // input scale

  linalg.generic {
    indexing_maps = [affine_map<(n,c,h,w) -> (n,c,h,w)>,   // input
                     affine_map<(n,c,h,w) -> (n,c,h,w)>],  // output
    iterator_types = ["parallel","parallel","parallel","parallel"]
  } ins(%input : memref<1x1x4x4xi8>)
    outs(%output : memref<1x1x4x4xf32>) {
  ^bb0(%q: i8, %out: f32):
    %ext  = arith.extsi %q    : i8  to i32      // sign-extend to i32
    %sub  = arith.subi %ext, %zero_point : i32  // subtract zero_point
    %fp   = arith.sitofp %sub : i32 to f32      // cast to float
    %val  = arith.mulf %fp, %scale : f32        // multiply by scale
    linalg.yield %val : f32
  }
  return
}

// ── Requantize: float32 tensor → int8 tensor ─────────────────────────────────
//
// For each element f (float32):
//   q = clamp(round(f / out_scale + out_zero_point), -128, 127)
//
// In linalg.generic body:
//   divf       : divide by output scale
//   math.round : round to nearest integer
//   addf       : add output zero_point (as float)
//   fptosi     : cast float → int32
//   trunci     : truncate int32 → int8 (with implicit clamp via saturation)

func.func @requantize_example(%input:  memref<1x1x4x4xf32>,
                               %output: memref<1x1x4x4xi8>) {
  %out_scale = arith.constant 0.05 : f32   // output scale
  %out_zp_f  = arith.constant 5.0  : f32  // output zero_point (as float)

  linalg.generic {
    indexing_maps = [affine_map<(n,c,h,w) -> (n,c,h,w)>,
                     affine_map<(n,c,h,w) -> (n,c,h,w)>],
    iterator_types = ["parallel","parallel","parallel","parallel"]
  } ins(%input : memref<1x1x4x4xf32>)
    outs(%output : memref<1x1x4x4xi8>) {
  ^bb0(%f: f32, %out: i8):
    %scaled   = arith.divf %f, %out_scale : f32           // f / out_scale
    %rounded  = math.roundeven %scaled : f32              // round to int
    %shifted  = arith.addf %rounded, %out_zp_f : f32     // add zero_point
    %as_int   = arith.fptosi %shifted : f32 to i32       // float → i32
    %as_i8    = arith.trunci %as_int : i32 to i8         // i32 → i8
    linalg.yield %as_i8 : i8
  }
  return
}
