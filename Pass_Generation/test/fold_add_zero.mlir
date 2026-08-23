// Case 1: zero on the RHS — addi %x, 0 → %x
func.func @test_rhs_zero(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %sum  = arith.addi %a, %b      : i32
  %res  = arith.addi %sum, %zero : i32   // expect: folded to %sum
  return %res : i32
}

// Case 2: zero on the LHS — addi 0, %x → %x
func.func @test_lhs_zero(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %sum  = arith.addi %a, %b      : i32
  %res  = arith.addi %zero, %sum : i32   // expect: folded to %sum (only if pattern checks LHS)
  return %res : i32
}

// Case 3: float zero — addf %x, 0.0 → %x
func.func @test_float_zero(%a: f32, %b: f32) -> f32 {
  %zero = arith.constant 0.0 : f32
  %sum  = arith.addf %a, %b      : f32
  %res  = arith.addf %sum, %zero : f32   // expect: folded only if pattern handles addf
  return %res : f32
}