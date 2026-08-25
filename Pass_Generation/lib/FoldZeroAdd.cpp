#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/Operation.h"



#include "Passes.h"


namespace mlir::learn {

    #define GEN_PASS_DEF_FOLDZEROADD
    #include "Passes.h.inc"

    namespace{
        struct FoldZeroAdd : public impl::FoldZeroAddBase<FoldZeroAdd> {
         
        void runOnOperation() override {

            func::FuncOp func = getOperation();

          
            func.walk([&](arith::AddIOp addOp) {
                if (auto rhsConst = addOp.getRhs().getDefiningOp<arith::ConstantOp>()){
                    auto intAtr = dyn_cast<IntegerAttr>(rhsConst.getValue());
                    if (intAtr && intAtr.getValue() == 0) {
                        addOp.replaceAllUsesWith(addOp.getLhs());
                        addOp.erase();
                    }
                }


                if (auto lhsConst = addOp.getLhs().getDefiningOp<arith::ConstantOp>()){
                    auto intAtr = dyn_cast<IntegerAttr>(lhsConst.getValue());
                    if (intAtr && intAtr.getValue() == 0) {
                        addOp.replaceAllUsesWith(addOp.getRhs());
                        addOp.erase();
                    }
                }

            });


        }




        };
    }
    std::unique_ptr<OperationPass<func::FuncOp>> createFoldZeroAddPass(){
    return std::make_unique<FoldZeroAdd>();
}

} // namespace mlir::learn

