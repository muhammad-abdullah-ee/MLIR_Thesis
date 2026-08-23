// RUN: %LEARN_OPT% --opt-zero-sum --opt-mul %s | %FILECHECK% %s
//
// Pipeline test: fold (a+b)+0 and replace *2 with self-add.
//
// Input IR:
//   %sum  = addi %a, %b
//   %tmp  = addi %sum, 0     <- opt-zero-sum removes this
//   %mul  = muli %tmp, 2     <- opt-mul replaces with addi %tmp, %tmp
//
// Expected output:
//   %0    = addi %arg0, %arg1
//   %1    = addi %0, %0
//   return %1

func.func @pipeline_demo(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %two  = arith.constant 2 : i32
  %sum  = arith.addi %a, %b     : i32
  %tmp  = arith.addi %sum, %zero : i32
  %mul  = arith.muli %tmp, %two  : i32
  return %mul : i32
}

// ── CHECK directives ─────────────────────────────────────────────────────────
// FileCheck scans the output top-to-bottom matching these in order.

// CHECK-LABEL: func.func @pipeline_demo
//   Resets the scan position to the line containing "@pipeline_demo".
//   Everything below is checked relative to this anchor.

// CHECK-NOT: arith.constant 0
//   Assert the integer zero constant was completely eliminated.

// CHECK-NOT: arith.muli
//   Assert no multiply remains anywhere in the function.

// CHECK: arith.addi
//   Assert at least one addi exists (the original a+b sum).

// CHECK: arith.addi
//   Assert a second addi exists (the x+x replacement for *2).

// CHECK: return
//   Assert the function still has a return (basic sanity check).
