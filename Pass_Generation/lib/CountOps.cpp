
#include "Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>

namespace mlir::learn{

    #define GEN_PASS_DEF_COUNTOPSPASS
    #include "Passes.h.inc"

    namespace{

        struct CountOpsPass : public impl::CountOpsPassBase<CountOpsPass> {
            void runOnOperation() override {

                func::FuncOp func = getOperation();

                llvm::StringMap<unsigned> counts;
                func.walk([&](Operation *Op){
                    counts[Op->getName().getStringRef()]++;
                });


                llvm::outs() << "CoutnOPs: " << func.getName() << "\n";
                for (auto &[name, count] : counts)
      llvm::outs() << "  " << name << ": " << count << "\n";


            }

        };

    }

    std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass(){
        return std::make_unique<CountOpsPass>();
    }

}
