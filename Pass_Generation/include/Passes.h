#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>


namespace mlir::learn{

    #define GEN_PASS_DECL
    #define GEN_PASS_REGISTRATION
    #include "Passes.h.inc"


    std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass();
    std::unique_ptr<OperationPass<func::FuncOp>> createFoldZeroAddPass();
    std::unique_ptr<OperationPass<func::FuncOp>> createZeroSumOptPass();
    std::unique_ptr<OperationPass<func::FuncOp>> createOptMulToSumPass();
    std::unique_ptr<OperationPass<func::FuncOp>> createLowerCalcToArithPassPass();

    std::unique_ptr<OperationPass<ModuleOp>> createModuleStatsPass();
    std::unique_ptr<OperationPass<ModuleOp>> createDeadFuncElimPass();
 }
