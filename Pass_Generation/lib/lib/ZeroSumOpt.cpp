#include "Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"


namespace mlir::learn {
    #define GEN_PASS_DEF_ZEROSUMOPT
    #include "Passes.h.inc"

    namespace{

        struct ZeroSumPattern : public OpRewritePattern<arith::AddIOp> {

            using OpRewritePattern::OpRewritePattern;

            LogicalResult matchAndRewrite(arith::AddIOp op, PatternRewriter &rewriter) const override {

                auto lhs = op.getLhs();
                auto rhs = op.getRhs();

                auto lhsConst = lhs.getDefiningOp<arith::ConstantOp>();
                auto rhsConst = rhs.getDefiningOp<arith::ConstantOp>();

                if (!lhsConst)
                    return failure();

                auto intAttr = dyn_cast<IntegerAttr>(lhsConst.getValue());
                if (intAttr && intAttr.getValue() == 0){
                    rewriter.replaceOp(op, rhs);
                    return success();
                }

                else return failure();

                if (!rhsConst)
                    return failure();

                auto intAttr_r = dyn_cast<IntegerAttr>(rhsConst.getValue());
                if (intAttr_r && intAttr_r.getValue() == 0){
                    rewriter.replaceOp(op, lhs);
                    return success();
                }
                else return failure();


            
                
            }

        };

    struct ZeroSumOpt : public impl::ZeroSumOptBase<ZeroSumOpt>{

        void runOnOperation() override {

            MLIRContext *context = &getContext();

            RewritePatternSet rewritePatterns(context);
            rewritePatterns.add<ZeroSumPattern>(context);

            if (failed(applyPatternsGreedily(getOperation(), std::move(rewritePatterns))))
                signalPassFailure();

        }
    };


    }

    std::unique_ptr<OperationPass<func::FuncOp>> createZeroSumOptPass(){
        return std::make_unique<ZeroSumOpt>();
    }

}




