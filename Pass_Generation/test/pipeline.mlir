func.func @pipeline_demo(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %two  = arith.constant 2 : i32
  %sum  = arith.addi %a, %b    : i32
  %tmp  = arith.addi %sum, %zero : i32
  %mul  = arith.muli %tmp, %two  : i32
  return %mul : i32
}