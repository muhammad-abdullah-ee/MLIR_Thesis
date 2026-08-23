//===----------------------------------------------------------------------===//
// tools/tutorial-opt.cpp
//
// A minimal mlir-opt clone that has our Tutorial passes registered.
// Run:  ./build/bin/tutorial-opt --help
//         to see all available passes including --count-ops, etc.
//===----------------------------------------------------------------------===//

#include "Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"  // standard MLIR canonicalize, inliner, etc.

int main(int argc, char **argv) {
  // ── 1. Register our Tutorial passes ──────────────────────────────────────
  mlir::tutorial::registerTutorialPasses();

  // ── 2. Register dialects the input MLIR may use ──────────────────────────
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect,
                  mlir::func::FuncDialect>();

  // ── 3. Hand control to the standard mlir-opt main loop ───────────────────
  // MlirOptMain parses CLI flags, reads MLIR from stdin or a file,
  // runs the requested passes, and prints the result.
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Tutorial MLIR optimizer\n", registry));
}
