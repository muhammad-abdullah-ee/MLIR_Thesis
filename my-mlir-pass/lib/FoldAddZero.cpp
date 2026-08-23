//===----------------------------------------------------------------------===//
// lib/FoldAddZero.cpp
//
// Pass 2: Fold arith.addi %x, 0  →  %x
//
// This pass demonstrates the OpRewritePattern / greedy rewriter style,
// which is the recommended approach for local, single-op rewrites.
//
// Key concepts shown here:
//   - Defining an OpRewritePattern<T>
//   - matchAndRewrite: return failure() to skip, success() to commit
//   - rewriter.replaceOp() — replaces the op and all its uses atomically
//   - applyPatternsAndFoldGreedily — drives the rewriter to a fixed point
//===----------------------------------------------------------------------===//

#include "Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::tutorial {

#define GEN_PASS_DEF_FOLDADDZEROPASS
#include "Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Pattern definition
//===----------------------------------------------------------------------===//

// OpRewritePattern<T> is a CRTP base that pre-filters to only call
// matchAndRewrite when the current op is of type T.
struct FoldAddZero : public OpRewritePattern<arith::AddIOp> {
  // Forward the constructor — required boilerplate.
  using OpRewritePattern::OpRewritePattern;

  // matchAndRewrite is called once per arith.addi op found in the function.
  // Return failure()  → "pattern did not match, try next pattern"
  // Return success()  → "pattern matched and IR was modified"
  LogicalResult matchAndRewrite(arith::AddIOp addOp,
                                PatternRewriter &rewriter) const override {

    // ── Step A: check that RHS is a constant zero ──────────────────────────
    // getDefiningOp<T>() walks up the SSA def-use chain and returns non-null
    // only if the defining op is exactly T.
    auto rhsConst = addOp.getRhs().getDefiningOp<arith::ConstantOp>();
    if (!rhsConst)
      return failure();  // RHS is not a constant — skip

    // Cast the attribute to IntegerAttr and read the integer value.
    auto intAttr = dyn_cast<IntegerAttr>(rhsConst.getValue());
    if (!intAttr || intAttr.getValue() != 0)
      return failure();  // constant is not zero — skip

    // ── Step B: replace the addi result with its LHS ───────────────────────
    // replaceOp(op, newValues) does two things atomically:
    //   1. Replaces all uses of op's results with newValues
    //   2. Erases op from the IR
    rewriter.replaceOp(addOp, addOp.getLhs());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass struct
//===----------------------------------------------------------------------===//

struct FoldAddZeroPass : public impl::FoldAddZeroPassBase<FoldAddZeroPass> {

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();

    // Collect all patterns into a RewritePatternSet.
    RewritePatternSet patterns(ctx);
    patterns.add<FoldAddZero>(ctx);

    // applyPatternsAndFoldGreedily runs the patterns repeatedly on every op
    // in the function until no pattern matches (fixed point).
    if (failed(applyPatternsGreedily(getOperation(),
                                     std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createFoldAddZeroPassPass() {
  return std::make_unique<FoldAddZeroPass>();
}

} // namespace mlir::tutorial
