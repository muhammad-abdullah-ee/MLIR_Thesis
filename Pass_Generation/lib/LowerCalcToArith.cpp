#include "Passes.h"
#include "Calc/CalcDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::learn {

#define GEN_PASS_DEF_LOWERCALCTOARITHPASS
#include "Passes.h.inc"

namespace {

struct LowerConst : public OpRewritePattern<calc::ConstOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(calc::ConstOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, op.getValueAttr());
    return success();
  }
};

struct LowerAdd : public OpRewritePattern<calc::AddOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(calc::AddOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::AddIOp>(op, op.getLhs(), op.getRhs());
    return success();
  }
};

struct LowerMul : public OpRewritePattern<calc::MulOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(calc::MulOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::MulIOp>(op, op.getLhs(), op.getRhs());
    return success();
  }
};

struct LowerCalcToArithPass
    : public impl::LowerCalcToArithPassBase<LowerCalcToArithPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();

    ConversionTarget target(getContext());
    target.addLegalDialect<arith::ArithDialect, func::FuncDialect>();
    target.addIllegalDialect<calc::CalcDialect>();

    RewritePatternSet patterns(&getContext());
    patterns.add<LowerConst, LowerAdd, LowerMul>(&getContext());

    if (failed(applyPartialConversion(func, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createLowerCalcToArithPassPass() {
  return std::make_unique<LowerCalcToArithPass>();
}

} // namespace mlir::learn
