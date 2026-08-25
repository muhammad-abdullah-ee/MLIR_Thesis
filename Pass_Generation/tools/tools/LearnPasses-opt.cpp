#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "Calc/CalcDialect.h"
#include "Passes.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/IR/DialectRegistry.h"

int main(int argc, char **argv){
    mlir::learn::registerlearnPasses();

    mlir::DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::calc::CalcDialect>();


    return mlir::asMainReturnCode(
        mlir::MlirOptMain(argc, argv, "Learn Passes optimizer\n", registry));

}