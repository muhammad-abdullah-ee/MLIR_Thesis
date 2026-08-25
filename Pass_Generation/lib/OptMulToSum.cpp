#include "Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::learn{
    #define GEN_PASS_DEF_OPTMULTOSUM
    #include "Passes.h.inc"


    namespace{
        static Value getMulOpr(arith::MulIOp mulop) {

            auto constop = [&](Value constant, Value other) -> Value {
                auto cstop = constant.getDefiningOp<arith::ConstantOp>();
                if (!cstop) return nullptr;

                auto intattr = dyn_cast<IntegerAttr>(cstop.getValue());
                if (intattr && intattr.getValue() == 2)
                    return other;
                return nullptr;
            };

            if (Value v = constop(mulop.getRhs(), mulop.getLhs())) return v;
            if (Value v = constop(mulop.getLhs(), mulop.getRhs())) return v;
            return nullptr;
        } 



        struct OptMulToSum : public impl::OptMulToSumBase<OptMulToSum>{

            void runOnOperation() override {

                func::FuncOp func = getOperation();

                llvm::SmallVector<arith::MulIOp> targets;
                func.walk([&](arith::MulIOp op) {
                    if (getMulOpr(op))
                        targets.push_back(op);
                });

                for (arith::MulIOp mulop : targets) {
                    Value x = getMulOpr(mulop);
                    OpBuilder builder(mulop);
                    Location loc = mulop.getLoc();

                    Value add_result =
                        builder.create<arith::AddIOp>(loc, x, x);
                        mulop.replaceAllUsesWith(add_result);
                        mulop.erase();

                }

                
            }
        };
    }

    std::unique_ptr<OperationPass<func::FuncOp>> createOptMulToSumPass(){
        return std::make_unique<OptMulToSum>();
    }



}