#ifndef CALC_DIALECT_TD
#define CALC_DIALECT_TD

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def CalcDialect : Dialect {
    let name = "calc";
    let summary = "simple dialect for learning";
    let cppNamespace = "::mlir::calc";
}

class Calc_Op<string mnemonic, list<Trait> traits = []>
    : Op<CalcDialect, mnemonic, traits>;

def Calc_ConstOp : Calc_Op<"const"> {
  let summary = "i32 integer constant";
  let arguments = (ins I32Attr:$value);    // attribute, not an SSA operand
  let results   = (outs I32:$result);
  let assemblyFormat = "$value attr-dict"; // prints: calc.const 42 : i32
}

def Calc_AddOp : Calc_Op<"add"> {
  let summary = "Add two i32 values";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results   = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs `:` type($result) attr-dict";
}

def Calc_MulOp : Calc_Op<"mul"> {
  let summary = "Multiply two i32 values";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results   = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs `:` type($result) attr-dict";
}

#endif // CALC_DIALECT_TD