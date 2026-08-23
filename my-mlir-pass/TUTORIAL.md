# MLIR Custom Pass Tutorial

A hands-on, step-by-step guide. Every file listed here is real — the project
lives in `my-mlir-pass/` and you can build and run it right now.

---

## What you will build

Three passes, each teaching a different technique:

| Pass | Flag | Technique | What it does |
|------|------|-----------|--------------|
| `CountOpsPass` | `--count-ops` | Read-only walk | Counts every op by name |
| `FoldAddZeroPass` | `--fold-add-zero` | `OpRewritePattern` | Removes `addi x, 0` |
| `MulToAddPass` | `--mul-to-add` | Manual walk + `OpBuilder` | Replaces `muli x, 2` → `addi x, x` |

By the end you will have a working `tutorial-opt` binary you can test against
real `.mlir` files.

---

## Prerequisites

- The torch-mlir build tree at `../torch-mlir/build/` (already present in this workspace).
- `cmake` and `ninja` from the venv: `source ../mlir_venv/bin/activate`.

---

## Project layout

```
my-mlir-pass/
├── CMakeLists.txt          ← root build file
├── include/
│   ├── CMakeLists.txt      ← runs mlir-tblgen on Passes.td
│   ├── Passes.td           ← TableGen pass declarations
│   └── Passes.h            ← public header (includes generated .h.inc)
├── lib/
│   ├── CMakeLists.txt      ← defines the TutorialPasses library
│   ├── CountOps.cpp        ← Pass 1
│   ├── FoldAddZero.cpp     ← Pass 2
│   ├── MulToAdd.cpp        ← Pass 3
│   └── PassRegistration.cpp← stub (satisfies LLVM's file-list rule)
├── tools/
│   ├── CMakeLists.txt
│   └── tutorial-opt.cpp    ← the mlir-opt-like driver binary
└── test/
    ├── count_ops.mlir
    ├── fold_add_zero.mlir
    ├── mul_to_add.mlir
    └── pipeline.mlir
```

---

## Step 0 — Build

```bash
cd my-mlir-pass
source ../mlir_venv/bin/activate
mkdir -p build && cd build
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja
```

The binary appears at `build/tools/tutorial-opt`.

---

## Step 1 — Declare passes in TableGen (`include/Passes.td`)

Every pass starts here. TableGen generates boilerplate so you don't write it
by hand.

```tablegen
include "mlir/Pass/PassBase.td"

def CountOpsPass : Pass<"count-ops", "mlir::func::FuncOp"> {
  let summary = "Print a count of each operation name found in the function";
}

def FoldAddZeroPass : Pass<"fold-add-zero", "mlir::func::FuncOp"> {
  let summary = "Fold arith.addi x, 0 into x";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def MulToAddPass : Pass<"mul-to-add", "mlir::func::FuncOp"> {
  let summary = "Replace arith.muli x, 2 with arith.addi x, x";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
```

**Key points:**
- `Pass<"flag", "AnchorOp">` — the flag is the `mlir-opt` name; the anchor is
  the operation type that `runOnOperation()` will receive.
- `dependentDialects` — dialects whose ops your pass *creates*. The pass manager
  pre-loads them so you don't get "dialect not registered" errors.
- `mlir-tblgen` turns this into `build/include/Passes.h.inc`, which contains:
  - `impl::CountOpsPassBase<T>` — the CRTP base class
  - `inline void registerCountOpsPass()` — registration helper
  - `inline void registerTutorialPasses()` — combined helper (named after
    the `-name Tutorial` argument in `include/CMakeLists.txt`)

---

## Step 2 — The public header (`include/Passes.h`)

```cpp
#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::tutorial {

// GEN_PASS_DECL   → declares impl::*Base<T> base classes
// GEN_PASS_REGISTRATION → declares inline register*Pass() helpers
// Both go in the header so they are visible to all translation units.
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "Passes.h.inc"

// Factory functions (defined in each pass's .cpp file).
std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass();
std::unique_ptr<OperationPass<func::FuncOp>> createFoldAddZeroPassPass();
std::unique_ptr<OperationPass<func::FuncOp>> createMulToAddPassPass();

} // namespace mlir::tutorial
```

**Why both `GEN_PASS_DECL` and `GEN_PASS_REGISTRATION` in the header?**  
The generated registration functions are `inline`. Inline functions must be
visible (i.e., defined) in every translation unit that uses them. Putting them
in the header achieves that.

---

## Step 3 — The `include/CMakeLists.txt`

```cmake
set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Tutorial)
add_public_tablegen_target(TutorialPassesIncGen)
```

`-name Tutorial` sets the group name used by the combined
`registerTutorialPasses()` function.

---

## Step 4 — Pass 1: Read-only walk (`lib/CountOps.cpp`)

```cpp
#define GEN_PASS_DEF_COUNTOPSPASS
#include "Passes.h.inc"

namespace {
struct CountOpsPass : public impl::CountOpsPassBase<CountOpsPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // walk() visits every nested op depth-first.
    // The lambda type parameter filters which ops are visited.
    llvm::StringMap<unsigned> counts;
    func.walk([&](Operation *op) {
      counts[op->getName().getStringRef()]++;
    });

    llvm::outs() << "=== CountOps: " << func.getName() << " ===\n";
    for (auto &[name, count] : counts)
      llvm::outs() << "  " << name << ": " << count << "\n";
  }
};
} // namespace
```

**What to learn here:**
- `#define GEN_PASS_DEF_COUNTOPSPASS` — pulls in the base class *definition*
  for this specific pass (CRTP). Each pass has its own `#define` guard.
- `getOperation()` — returns the anchor op. The type is already `func::FuncOp`
  because it's encoded in the base class template.
- `op.walk(lambda)` — DFS traversal. The lambda can take `Operation *` (all
  ops) or `SpecificOpType` (filtered). Return `WalkResult::interrupt()` to stop
  early.
- This pass only reads IR — no `signalPassFailure()` needed.

**Run:**
```bash
./build/tools/tutorial-opt --count-ops test/count_ops.mlir
```
```
=== CountOps: my_func ===
  arith.muli: 1
  arith.constant: 2
  arith.addi: 2
  func.func: 1
  func.return: 1
```

---

## Step 5 — Pass 2: `OpRewritePattern` (`lib/FoldAddZero.cpp`)

The rewrite-pattern style is the preferred approach for **local, single-op
rewrites** — where one op can be directly replaced by examining only its
immediate operands.

```cpp
#define GEN_PASS_DEF_FOLDADDZEROPASS
#include "Passes.h.inc"

namespace {

// OpRewritePattern<T> — called only when the current op is T.
struct FoldAddZero : public OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddIOp addOp,
                                PatternRewriter &rewriter) const override {
    // Step A: walk up the def-use chain to find the producing op.
    auto rhsConst = addOp.getRhs().getDefiningOp<arith::ConstantOp>();
    if (!rhsConst)
      return failure();  // not a constant — skip

    auto ia = dyn_cast<IntegerAttr>(rhsConst.getValue());
    if (!ia || ia.getValue() != 0)
      return failure();  // not zero — skip

    // Step B: replace op. replaceOp() atomically:
    //   1. redirects all uses of addOp's result to addOp.getLhs()
    //   2. erases addOp
    rewriter.replaceOp(addOp, addOp.getLhs());
    return success();
  }
};

struct FoldAddZeroPass : public impl::FoldAddZeroPassBase<FoldAddZeroPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<FoldAddZero>(ctx);

    // applyPatternsGreedily: applies patterns until fixed point (no match).
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
```

**What to learn here:**

| Concept | Explanation |
|---------|-------------|
| `getDefiningOp<T>()` | Walks up SSA to find producer; null if type mismatch |
| `dyn_cast<T>(attr)` | Safe type cast; null on failure |
| `failure()` / `success()` | Signal "skip" or "committed a change" |
| `rewriter.replaceOp(op, vals)` | Atomic replace-all-uses + erase |
| `applyPatternsGreedily` | Fixed-point driver; runs patterns repeatedly |
| `signalPassFailure()` | Marks the pass as failed (propagates to the PM) |

**Run:**
```bash
./build/tools/tutorial-opt --fold-add-zero test/fold_add_zero.mlir
```
The `addi %mul, %zero` line disappears and `return %add0` becomes `return %mul`.

---

## Step 6 — Pass 3: Manual walk + `OpBuilder` (`lib/MulToAdd.cpp`)

Use this style when the replacement **requires building new ops**, not just
forwarding an existing Value — or when you need to inspect **relative op order**
in a block (which the rewriter does not expose).

```cpp
#define GEN_PASS_DEF_MULTOADDPASS
#include "Passes.h.inc"

namespace {

// Helper: match muli %x, 2 or muli 2, %x; return %x or nullptr.
static Value getMulByTwoLhs(arith::MulIOp mulOp) {
  auto tryConst = [&](Value constant, Value other) -> Value {
    auto cstOp = constant.getDefiningOp<arith::ConstantOp>();
    if (!cstOp) return nullptr;
    auto ia = dyn_cast<IntegerAttr>(cstOp.getValue());
    return (ia && ia.getValue() == 2) ? other : nullptr;
  };
  if (Value v = tryConst(mulOp.getRhs(), mulOp.getLhs())) return v;
  if (Value v = tryConst(mulOp.getLhs(), mulOp.getRhs())) return v;
  return nullptr;
}

struct MulToAddPass : public impl::MulToAddPassBase<MulToAddPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // Step 1: COLLECT before modifying.
    // Never modify IR while iterating — the iterator can be invalidated.
    llvm::SmallVector<arith::MulIOp> targets;
    func.walk([&](arith::MulIOp op) {
      if (getMulByTwoLhs(op)) targets.push_back(op);
    });

    // Step 2: Transform.
    for (arith::MulIOp mulOp : targets) {
      Value x = getMulByTwoLhs(mulOp);

      // OpBuilder(op) sets the insertion point to just BEFORE mulOp.
      OpBuilder builder(mulOp);
      Location loc = mulOp.getLoc();  // carry source location info forward

      // Build the new op. builder.create<T>() returns the op; .getResult()
      // gets its SSA Value.
      Value addResult = builder.create<arith::AddIOp>(loc, x, x).getResult();

      // RAUW: redirect every use of mulOp's result, then erase.
      mulOp.getResult().replaceAllUsesWith(addResult);
      mulOp.erase();
    }
  }
};

} // namespace
```

**What to learn here:**

| Concept | Explanation |
|---------|-------------|
| Collect-then-transform | Avoids iterator invalidation during erasure |
| `OpBuilder(op)` | Positions builder before `op` |
| `builder.create<T>(loc, args...)` | Inserts op at current insertion point |
| `op.getLoc()` | Source location — always propagate to new ops |
| `replaceAllUsesWith(v)` | Redirect all uses of a `Value`; does not erase |
| `op.erase()` | Removes op; safe only after all uses are gone |

**Run:**
```bash
./build/tools/tutorial-opt --mul-to-add test/mul_to_add.mlir
```
`arith.muli %0, %c2_i32` becomes `arith.addi %0, %0`.

---

## Step 7 — The driver binary (`tools/tutorial-opt.cpp`)

```cpp
int main(int argc, char **argv) {
  // 1. Register our passes with the global registry.
  mlir::tutorial::registerTutorialPasses();

  // 2. Register dialects the input MLIR may reference.
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect>();

  // 3. Hand off to the standard mlir-opt loop.
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Tutorial optimizer\n", registry));
}
```

`MlirOptMain` handles: CLI parsing, file I/O, pass pipeline string parsing,
IR printing, and `--help`. You get all of that for free.

---

## Step 8 — Run the full pipeline

```bash
./build/tools/tutorial-opt \
  --count-ops --fold-add-zero --mul-to-add --count-ops \
  test/pipeline.mlir
```

**Before** (first `--count-ops`):
```
arith.muli: 1,  arith.constant: 2,  arith.addi: 2
```

**After** (second `--count-ops`):
```
arith.constant: 1,  arith.addi: 2
```

The `addi … 0` was folded away, the `muli … 2` was replaced by `addi`, and the
now-unused `constant 2` was also folded by the greedy rewriter's built-in
canonicalization.

---

## Common `OpBuilder` insertion point reference

```cpp
OpBuilder b(op);                         // insert BEFORE op
b.setInsertionPointAfter(op);            // insert AFTER op
b.setInsertionPointToStart(&block);      // insert at block START
b.setInsertionPointToEnd(&block);        // insert at block END
b.setInsertionPointAfterValue(value);    // after the op that defines value

// Save/restore the insertion point automatically on scope exit:
{
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module.getBody());
  b.create<func::FuncOp>(...);  // inserts at module scope
}
// b's insertion point is now restored to what it was before the guard
```

---

## Adding more patterns: the right way

For non-trivial passes, split patterns into separate structs and add them all
to the same `RewritePatternSet`:

```cpp
RewritePatternSet patterns(ctx);
patterns.add<FoldAddZero>(ctx);
patterns.add<FoldMulOne>(ctx);
patterns.add<FoldSubSelf>(ctx);
applyPatternsGreedily(getOperation(), std::move(patterns));
```

Each pattern fires independently; the greedy driver re-applies all of them
until none matches.

---

## When to use which style

| Situation | Style to use |
|-----------|-------------|
| One op → one value (no new ops built) | `OpRewritePattern` + greedy |
| One op → one new op of same type | `OpRewritePattern` + greedy |
| Multi-op sequence (producer + consumer) | Manual walk |
| Need relative order of ops in a block | Manual walk |
| Complex book-keeping across ops | Manual walk |
| Simple local algebraic simplification | `OpRewritePattern` + greedy |

---

## Debugging checklist

```bash
# See IR after every pass:
./build/tools/tutorial-opt --mlir-print-ir-after-all \
  --fold-add-zero test/fold_add_zero.mlir

# Verify IR structure after every pass (catches dominance / type errors):
./build/tools/tutorial-opt --verify-each \
  --fold-add-zero test/fold_add_zero.mlir

# Print IR when a pass signals failure:
./build/tools/tutorial-opt --mlir-print-ir-after-failure \
  --my-broken-pass test/input.mlir
```

Inside a pass, `op->dump()` prints the op to stderr at any point — useful for
quick inspection during development.

---

## Summary of all boilerplate explained

```
Passes.td
  └── mlir-tblgen -gen-pass-decls -name Tutorial
        └── Passes.h.inc
              ├── impl::CountOpsPassBase<T>          (CRTP base)
              ├── inline registerCountOpsPass()       (per-pass registration)
              └── inline registerTutorialPasses()     (all-at-once registration)

Passes.h (inside mlir::tutorial namespace)
  ├── #define GEN_PASS_DECL       → base class declarations
  ├── #define GEN_PASS_REGISTRATION → inline register*() helpers
  └── #include "Passes.h.inc"
      + factory function declarations

CountOps.cpp / FoldAddZero.cpp / MulToAdd.cpp
  ├── #define GEN_PASS_DEF_<PASSNAME>  → base class DEFINITION for this pass
  ├── #include "Passes.h.inc"
  ├── struct MyPass : impl::MyPassBase<MyPass>
  │     └── void runOnOperation()
  └── createMyPassPass() factory

tutorial-opt.cpp
  ├── registerTutorialPasses()   → puts passes into the global registry
  ├── DialectRegistry            → declares what dialects the binary knows
  └── MlirOptMain()              → standard mlir-opt entry point
```
