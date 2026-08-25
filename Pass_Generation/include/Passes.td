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

def ModuleStats : Pass<"module-stats", "mlir::ModuleOp">{
    let summary = "Counts the ops accross all the functions in the module.";
}

def DeadFuncElim : Pass<"dead-func-elim", "mlir::ModuleOp">{
    let summary = "eliminates unused functions";
}

def LowerCalcToArithPass : Pass<"lower-calc-to-arith", "mlir::func::FuncOp"> {
    let summary = "Lower calc dialect ops to arith dialect";
    let dependentDialects = ["mlir::arith::ArithDialect"];
}

#endif //LEARNPASS

