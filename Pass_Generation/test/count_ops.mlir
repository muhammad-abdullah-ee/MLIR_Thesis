func.func @my_func(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %two  = arith.constant 2 : i32
  %sum  = arith.addi %a, %b    : i32
  %mul  = arith.muli %sum, %two : i32
  %add0 = arith.addi %mul, %zero : i32
  return %add0 : i32
}