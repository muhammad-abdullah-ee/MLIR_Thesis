func.func @my_func(%a: i32, %b: i32) -> i32 {
  %two = arith.constant 2 : i32
  %sum = arith.addi %a, %b    : i32
  %mul = arith.muli %sum, %two : i32
  return %mul : i32
}