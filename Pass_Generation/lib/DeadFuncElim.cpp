#include "Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::learn{
    #define GEN_PASS_DEF_DEADFUNCELIM
    #include "Passes.h.inc"

    namespace{

        struct DeadFuncElim : public impl::DeadFuncElimBase<DeadFuncElim> {
            void runOnOperation() override {

                ModuleOp module = getOperation();
                llvm::DenseSet<StringRef> CalledFuncs;

                module.walk([&](func::CallOp callops) {
                    CalledFuncs.insert(callops.getCallee());
                });

                llvm::SmallVector<func::FuncOp> FuncsToErase;
                module.walk([&](func::FuncOp func){
                    if (func.isPublic() || CalledFuncs.count(func.getName())) {
                        return;
                    }

                    FuncsToErase.push_back(func);
                });

                for (func::FuncOp func : FuncsToErase){
                    llvm::outs() << "erasing function @" << func.getName() << "\n";
                    func.erase();
                }

            }
        };

    } // end anonymous namespace

    std::unique_ptr<OperationPass<ModuleOp>> createDeadFuncElimPass(){
        return std::make_unique<DeadFuncElim>();
    }
} // end namespace mlir::learn