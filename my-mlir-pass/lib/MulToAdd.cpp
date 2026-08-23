//===----------------------------------------------------------------------===//
// lib/MulToAdd.cpp
//
// Pass 3: Replace arith.muli %x, 2  →  arith.addi %x, %x
//
// This pass demonstrates the manual-walk + OpBuilder style, which is
// necessary when the replacement requires building new ops (not just
// forwarding an existing Value).
//
// Key concepts shown here:
//   - Collecting target ops with walk() before modifying
//   - OpBuilder and insertion points
//   - Building a new op and RAUW (replaceAllUsesWith)
//   - Manual erasure
//===----------------------------------------------------------------------===//

#include "Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::tutorial {

#define GEN_PASS_DEF_MULTOADDPASS
#include "Passes.h.inc"

namespace {

// ── Helper: is this muli a "multiply by 2"? ──────────────────────────────────
// Returns the non-constant operand (i.e., %x) or nullptr if the pattern
// does not match.
static Value getMulByTwoLhs(arith::MulIOp mulOp) {
  // Try RHS = 2 first (most natural form: muli %x, 2).
  auto tryConst = [&](Value constant, Value other) -> Value {
    auto cstOp = constant.getDefiningOp<arith::ConstantOp>();
    if (!cstOp) return nullptr;
    auto ia = dyn_cast<IntegerAttr>(cstOp.getValue());
    if (ia && ia.getValue() == 2)
      return other;
    return nullptr;
  };

  if (Value v = tryConst(mulOp.getRhs(), mulOp.getLhs())) return v;
  if (Value v = tryConst(mulOp.getLhs(), mulOp.getRhs())) return v;
  return nullptr;
}

// ── Pass ─────────────────────────────────────────────────────────────────────

struct MulToAddPass : public impl::MulToAddPassBase<MulToAddPass> {

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // ── Step 1: collect targets ────────────────────────────────────────────
    // NEVER modify the IR while iterating with walk() — the iterator may be
    // invalidated.  Collect first, then transform.
    llvm::SmallVector<arith::MulIOp> targets;
    func.walk([&](arith::MulIOp op) {
      if (getMulByTwoLhs(op))
        targets.push_back(op);
    });

    // ── Step 2: replace each matched op ───────────────────────────────────
    for (arith::MulIOp mulOp : targets) {
      Value x = getMulByTwoLhs(mulOp);  // the non-constant operand

      // OpBuilder(op) positions the builder to insert BEFORE mulOp.
      // All new ops created will be placed at this point.
      OpBuilder builder(mulOp);
      Location loc = mulOp.getLoc();  // preserve source location

      // Build the replacement: arith.addi %x, %x
      // builder.create<T>(loc, args...) creates op T and inserts at the
      // current insertion point.
      Value addResult =
          builder.create<arith::AddIOp>(loc, x, x).getResult();

      // RAUW: redirect every use of mulOp's result to the new addi result.
      mulOp.getResult().replaceAllUsesWith(addResult);

      // Now it is safe to erase: mulOp has no more uses.
      mulOp.erase();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createMulToAddPassPass() {
  return std::make_unique<MulToAddPass>();
}

} // namespace mlir::tutorial
