#ifndef LEARNPASS
#define LEARNPASS

include "mlir/Pass/PassBase.td"

def CountOpsPass : Pass<"count-ops", "mlir::func::FuncOp">{

    let summary = "Counts the number of operations it can find";

}

def FoldZeroAdd : Pass<"fold-zero-sum", "mlir::func::FuncOp">{
    let summary = "Fold addition of zero with a number to the number itself";
    let dependentDialects = ["mlir::arith::ArithDialect"];
}


def ZeroSumOpt : Pass<"opt-zero-sum", "mlir::func::FuncOp">{
    let summary = "Pattern rewrite oprimization for zero sum";
}

def OptMulToSum : Pass<"opt-mul", "mlir::func::FuncOp">{
    let summary = "Replaces multiplication by 2 with self sum";
}

#endif //LEARNPASS

