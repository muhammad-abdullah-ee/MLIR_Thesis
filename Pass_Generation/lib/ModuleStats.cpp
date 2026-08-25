#include "Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>
#include "llvm/ADT/StringMap.h"

namespace mlir::learn{
    #define GEN_PASS_DEF_MODULESTATS
    #include "Passes.h.inc"

    namespace{
        
        struct ModuleStats : public impl::ModuleStatsBase<ModuleStats> {
            void runOnOperation() override{

                unsigned int totalOps = 0;
                unsigned int totalFuncs = 0;

                ModuleOp module = getOperation();

                module.walk([&](func::FuncOp func){
                    llvm::StringMap<unsigned> counts;
                    func.walk([&](Operation *op){
                        counts[op->getName().getStringRef()]++;
                        totalOps++;
                    });
                    llvm::outs() << "===" << func.getName() << "===\n";
                    for(auto &[name, count] : counts){
                        llvm::outs() << " " << name << ": " << count << "\n";
                    }

                    totalFuncs++;
                });

                llvm::outs() << "Total funcs: " << totalFuncs << "\n";
                llvm::outs() << "Total ops: " << totalOps << "\n";
            }
        };
    }

    std::unique_ptr<OperationPass<ModuleOp>> createModuleStatsPass(){
        return std::make_unique<ModuleStats>();
    }
}