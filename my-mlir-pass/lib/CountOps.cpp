//===----------------------------------------------------------------------===//
// lib/CountOps.cpp
//
// Pass 1: Count operations.
//
// This is a read-only diagnostic pass — it never modifies the IR.
// It demonstrates:
//   - walking the IR with op.walk()
//   - collecting data into an llvm::StringMap
//   - emitting output without modifying the IR (no signalPassFailure needed)
//===----------------------------------------------------------------------===//

#include "Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::tutorial {

// Pull in the generated base class for CountOpsPass only.
#define GEN_PASS_DEF_COUNTOPSPASS
#include "Passes.h.inc"

namespace {

struct CountOpsPass : public impl::CountOpsPassBase<CountOpsPass> {

  void runOnOperation() override {
    func::FuncOp func = getOperation();  // the anchor op

    // ── 1. Walk the IR and tally op names ──────────────────────────────────
    // walk() visits every nested operation depth-first.
    // The lambda is templated on the argument type — here we use Operation*
    // to match every op regardless of dialect.
    llvm::StringMap<unsigned> counts;
    func.walk([&](Operation *op) {
      counts[op->getName().getStringRef()]++;
    });

    // ── 2. Print the tally ─────────────────────────────────────────────────
    llvm::outs() << "=== CountOps: " << func.getName() << " ===\n";
    for (auto &[name, count] : counts)
      llvm::outs() << "  " << name << ": " << count << "\n";
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass() {
  return std::make_unique<CountOpsPass>();
}

} // namespace mlir::tutorial
