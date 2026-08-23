//===----------------------------------------------------------------------===//
// include/Passes.h
// Public header for all Tutorial passes.
// Include this file whenever you want to use or register these passes.
//===----------------------------------------------------------------------===//

#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::tutorial {

// Pull in generated base classes and the combined registerTutorialPasses().
// GEN_PASS_REGISTRATION generates inline functions — must be in the header.
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "Passes.h.inc"

// Factory functions — one per pass.
std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass();
std::unique_ptr<OperationPass<func::FuncOp>> createFoldAddZeroPassPass();
std::unique_ptr<OperationPass<func::FuncOp>> createMulToAddPassPass();

} // namespace mlir::tutorial
