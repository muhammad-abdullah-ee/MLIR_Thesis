# MLIR Custom Pass — Build From Scratch

This tutorial walks you through creating the entire project yourself, file by
file, from an empty directory. Every command is meant to be typed in order.

Throughout this tutorial:
- `MLIR_BUILD` = `/home/abdulmuha/Thesis/torch-mlir/build`
- The new project lives at `~/Thesis/learn-mlir-pass/`

---

## 0. Activate the build environment

```bash
cd ~/Thesis
source mlir_venv/bin/activate
```

Verify the tools are available:

```bash
which cmake ninja
cmake --version          # should print 3.x
ninja --version
ls torch-mlir/build/bin/mlir-tblgen   # must exist
```

---

## 1. Create the directory skeleton

```bash
mkdir -p learn-mlir-pass/{include,lib,tools,test}
cd learn-mlir-pass
```

You now have:

```
learn-mlir-pass/
├── include/
├── lib/
├── tools/
└── test/
```

---

## 2. Root `CMakeLists.txt`

This is the top-level build file. It finds the pre-built MLIR/LLVM installation
and sets up include paths.

```bash
cat > CMakeLists.txt << 'EOF'
cmake_minimum_required(VERSION 3.20)
project(LearnMLIRPass C CXX)   # C is required by HandleLLVMOptions.cmake

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Point at the MLIR and LLVM build trees.
set(MLIR_DIR  "/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/mlir"
    CACHE PATH "Path to MLIRConfig.cmake")
set(LLVM_DIR  "/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/llvm"
    CACHE PATH "Path to LLVMConfig.cmake")

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

# Pull in MLIR/LLVM CMake helpers (add_mlir_library, mlir_tablegen, …)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(AddMLIR)
include(AddLLVM)
include(HandleLLVMOptions)   # matches compiler flags to how MLIR was built

include_directories(SYSTEM ${MLIR_INCLUDE_DIRS})
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
include_directories(${CMAKE_SOURCE_DIR}/include)   # our own headers
include_directories(${CMAKE_BINARY_DIR}/include)   # generated .h.inc files

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
EOF
```

**Three things to understand:**

1. `project(... C CXX)` — LLVM's `HandleLLVMOptions.cmake` probes the C
   compiler for flag support. You must enable C even if you write no C code.

2. `MLIR_DIR` / `LLVM_DIR` — these point CMake at the pre-built
   `MLIRConfig.cmake` / `LLVMConfig.cmake` files that export targets and
   include paths. After `find_package(MLIR ...)`, CMake knows:
   - `${MLIR_INCLUDE_DIRS}` — where MLIR headers live
   - `${MLIR_CMAKE_DIR}` — where `AddMLIR.cmake` lives
   - All the `MLIR*` library targets like `MLIRArithDialect`

3. `include_directories(${CMAKE_BINARY_DIR}/include)` — `mlir-tblgen` writes
   `Passes.h.inc` into the *build* tree, not the source tree. This line makes
   `#include "Passes.h.inc"` work from any `.cpp` file.

---

## 3. `include/Passes.td` — the TableGen pass declarations

`mlir-tblgen` reads this file and generates the boilerplate C++ you would
otherwise write by hand: base classes, option fields, registration functions.

```bash
cat > include/Passes.td << 'EOF'
#ifndef LEARN_PASSES
#define LEARN_PASSES

include "mlir/Pass/PassBase.td"

// Pass 1 — read-only diagnostic
def CountOpsPass : Pass<"count-ops", "mlir::func::FuncOp"> {
  let summary = "Print a count of each operation name found in the function";
}

// Pass 2 — OpRewritePattern style
def FoldAddZeroPass : Pass<"fold-add-zero", "mlir::func::FuncOp"> {
  let summary = "Fold arith.addi x, 0 into x";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

// Pass 3 — manual walk + OpBuilder style
def MulToAddPass : Pass<"mul-to-add", "mlir::func::FuncOp"> {
  let summary = "Replace arith.muli x, 2 with arith.addi x, x";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

#endif // LEARN_PASSES
EOF
```

**The `Pass<"flag", "AnchorOp">` macro explained:**

- `"flag"` becomes the `mlir-opt` CLI name: `--count-ops`.
- `"AnchorOp"` is the C++ type your `runOnOperation()` receives.
  Common choices:
  - `"mlir::func::FuncOp"` — transforms scoped to a single function
  - `"mlir::ModuleOp"` — cross-function work, symbol table changes

- `dependentDialects` — dialects whose ops your pass **creates**.
  The pass manager pre-loads them. Forgetting this causes a "dialect not
  registered" error at runtime.

**What `mlir-tblgen` generates from this:**
- `impl::CountOpsPassBase<T>` — CRTP base; `getOperation()` returns
  `mlir::func::FuncOp` already cast.
- `inline void registerCountOpsPass()` — registers the pass flag.
- `inline void registerLearnPasses()` — registers all passes at once
  (name comes from `-name Learn` in the next step).

---

## 4. `include/CMakeLists.txt` — run mlir-tblgen

```bash
cat > include/CMakeLists.txt << 'EOF'
set(LLVM_TARGET_DEFINITIONS Passes.td)

# Generate Passes.h.inc in ${CMAKE_BINARY_DIR}/include/
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Learn)

# Expose a CMake target that other targets can DEPENDS on,
# ensuring the .inc file exists before any .cpp is compiled.
add_public_tablegen_target(LearnPassesIncGen)
EOF
```

The `-name Learn` argument sets the group name for the combined registration
function: `registerLearnPasses()`.

---

## 5. `include/Passes.h` — the public header

Every `.cpp` file includes this. It wires together the generated code and the
factory function declarations.

```bash
cat > include/Passes.h << 'EOF'
#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::learn {

// GEN_PASS_DECL       → impl::*Base<T> base class declarations
// GEN_PASS_REGISTRATION → inline register*Pass() helpers
//
// Both are placed here (not in a .cpp) because the register functions are
// `inline` — they must be defined in every translation unit that calls them.
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "Passes.h.inc"

// Factory functions — implemented in each pass's .cpp file.
std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass();
std::unique_ptr<OperationPass<func::FuncOp>> createFoldAddZeroPassPass();
std::unique_ptr<OperationPass<func::FuncOp>> createMulToAddPassPass();

} // namespace mlir::learn
EOF
```

**The `#define` / `#include` pattern:**

The generated `Passes.h.inc` is a single file that contains *everything* —
base classes, declarations, definitions, and registration — all gated behind
`#ifdef` guards. You select what to include by defining the right macro before
the `#include`:

| Macro | What it pulls in |
|-------|-----------------|
| `GEN_PASS_DECL` | `impl::*Base<T>` declarations for all passes |
| `GEN_PASS_DEF_COUNTOPSPASS` | Full definition of `CountOpsPassBase<T>` only |
| `GEN_PASS_REGISTRATION` | `inline register*Pass()` functions for all passes |

In each `.cpp` you will use `GEN_PASS_DEF_<PASSNAME>` to pull in only the
base class definition needed for that file.

---

## 6. `lib/CountOps.cpp` — Pass 1: read-only walk

```bash
cat > lib/CountOps.cpp << 'EOF'
#include "Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::learn {

// Pull in the base class DEFINITION for CountOpsPass only.
#define GEN_PASS_DEF_COUNTOPSPASS
#include "Passes.h.inc"

namespace {

struct CountOpsPass : public impl::CountOpsPassBase<CountOpsPass> {

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // walk() visits every nested operation, depth-first.
    // The lambda argument type filters which ops are visited:
    //   Operation*          → match all ops
    //   arith::AddIOp       → match only arith.addi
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

std::unique_ptr<OperationPass<func::FuncOp>> createCountOpsPassPass() {
  return std::make_unique<CountOpsPass>();
}

} // namespace mlir::learn
EOF
```

**Key points:**

- `#define GEN_PASS_DEF_COUNTOPSPASS` before the `.h.inc` include — this
  pulls in the base class definition *only* for this pass. Each `.cpp` file
  has its own guard.
- `getOperation()` returns the anchor op. Because `CountOpsPassBase<T>`
  inherits from `OperationPass<func::FuncOp>`, the return type is already
  `func::FuncOp` — no cast needed.
- This pass never modifies the IR, so no `signalPassFailure()` is needed.

---

## 7. `lib/FoldAddZero.cpp` — Pass 2: `OpRewritePattern`

```bash
cat > lib/FoldAddZero.cpp << 'EOF'
#include "Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::learn {

#define GEN_PASS_DEF_FOLDADDZEROPASS
#include "Passes.h.inc"

namespace {

// OpRewritePattern<T>: the framework calls matchAndRewrite() once per
// arith.addi op in the function.
struct FoldAddZero : public OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern::OpRewritePattern;  // inherit constructors

  LogicalResult matchAndRewrite(arith::AddIOp addOp,
                                PatternRewriter &rewriter) const override {
    // getDefiningOp<T>() walks up the SSA def-use chain.
    // Returns non-null only if the defining op is exactly T.
    auto rhsConst = addOp.getRhs().getDefiningOp<arith::ConstantOp>();
    if (!rhsConst)
      return failure();  // RHS has no constant producer — skip

    auto ia = dyn_cast<IntegerAttr>(rhsConst.getValue());
    if (!ia || ia.getValue() != 0)
      return failure();  // constant is not zero — skip

    // replaceOp(op, newVals) atomically:
    //   1. Replaces all uses of addOp's results with newVals
    //   2. Erases addOp
    rewriter.replaceOp(addOp, addOp.getLhs());
    return success();
  }
};

struct FoldAddZeroPass : public impl::FoldAddZeroPassBase<FoldAddZeroPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldAddZero>(&getContext());

    // Applies all patterns repeatedly until none matches (fixed point).
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createFoldAddZeroPassPass() {
  return std::make_unique<FoldAddZeroPass>();
}

} // namespace mlir::learn
EOF
```

**The `OpRewritePattern` contract:**
- Return `failure()` to say "I did not match — try the next pattern."
- Return `success()` to say "I modified the IR — the rewriter may re-run
  other patterns on affected ops."
- Never modify IR directly inside `matchAndRewrite` — always go through
  the `rewriter` parameter. It tracks what changed for correctness.

---

## 8. `lib/MulToAdd.cpp` — Pass 3: manual walk + `OpBuilder`

```bash
cat > lib/MulToAdd.cpp << 'EOF'
#include "Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::learn {

#define GEN_PASS_DEF_MULTOADDPASS
#include "Passes.h.inc"

namespace {

// Returns the non-constant operand of muli %x, 2 (or muli 2, %x), or nullptr.
static Value getMulByTwoOperand(arith::MulIOp mulOp) {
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

    // RULE: never erase or create ops while walk() is iterating.
    // Collect targets first, then transform.
    llvm::SmallVector<arith::MulIOp> targets;
    func.walk([&](arith::MulIOp op) {
      if (getMulByTwoOperand(op))
        targets.push_back(op);
    });

    for (arith::MulIOp mulOp : targets) {
      Value x = getMulByTwoOperand(mulOp);

      // OpBuilder(op) positions the insertion point BEFORE mulOp.
      // New ops are inserted at the current insertion point.
      OpBuilder builder(mulOp);

      // builder.create<T>(loc, args...) builds and inserts the op.
      // Always carry the original location forward.
      Value result =
          builder.create<arith::AddIOp>(mulOp.getLoc(), x, x).getResult();

      // replaceAllUsesWith: redirect every use of mulOp's result.
      // erase: safe now because mulOp has no more uses.
      mulOp.getResult().replaceAllUsesWith(result);
      mulOp.erase();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createMulToAddPassPass() {
  return std::make_unique<MulToAddPass>();
}

} // namespace mlir::learn
EOF
```

**`OpBuilder` insertion point summary:**

| Call | Where new ops appear |
|------|----------------------|
| `OpBuilder(op)` | Before `op` |
| `b.setInsertionPointAfter(op)` | After `op` |
| `b.setInsertionPointToStart(&block)` | First position in block |
| `b.setInsertionPointToEnd(&block)` | Last position in block |
| `b.setInsertionPointAfterValue(v)` | After the op that defines `v` |

---

## 9. `lib/CMakeLists.txt`

```bash
cat > lib/CMakeLists.txt << 'EOF'
add_mlir_library(LearnPasses
  CountOps.cpp
  FoldAddZero.cpp
  MulToAdd.cpp

  DEPENDS
    LearnPassesIncGen       # ensures Passes.h.inc exists before compiling

  LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRPass
    MLIRTransforms          # applyPatternsGreedily
    MLIRTransformUtils
)
EOF
```

**Important:** LLVM's build system enforces that every `.cpp` file in a
directory is listed in `add_mlir_library`. If you add a new file, add it
here too — otherwise CMake will error with "Found erroneous configuration".

---

## 10. `tools/tutorial-opt.cpp` — the driver binary

```bash
cat > tools/tutorial-opt.cpp << 'EOF'
#include "Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  // 1. Register our passes with the global pass registry.
  //    registerLearnPasses() is the inline function generated by mlir-tblgen.
  mlir::learn::registerLearnPasses();

  // 2. Declare which dialects the input MLIR may reference.
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect,
                  mlir::func::FuncDialect>();

  // 3. Hand control to the standard mlir-opt loop.
  //    It handles: arg parsing, file I/O, pass pipeline, IR printing, --help.
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Learn-MLIR optimizer\n", registry));
}
EOF
```

---

## 11. `tools/CMakeLists.txt`

```bash
cat > tools/CMakeLists.txt << 'EOF'
add_llvm_executable(learn-opt tutorial-opt.cpp)

target_link_libraries(learn-opt PRIVATE
  LearnPasses
  MLIROptLib
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  MLIRSupport
  MLIRIR
)
EOF
```

---

## 12. Write the test `.mlir` files

```bash
cat > test/count_ops.mlir << 'EOF'
func.func @my_func(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %two  = arith.constant 2 : i32
  %sum  = arith.addi %a, %b    : i32
  %mul  = arith.muli %sum, %two : i32
  %add0 = arith.addi %mul, %zero : i32
  return %add0 : i32
}
EOF

cat > test/fold_add_zero.mlir << 'EOF'
func.func @my_func(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %two  = arith.constant 2 : i32
  %sum  = arith.addi %a, %b    : i32
  %mul  = arith.muli %sum, %two : i32
  %add0 = arith.addi %mul, %zero : i32
  return %add0 : i32
}
EOF

cat > test/mul_to_add.mlir << 'EOF'
func.func @my_func(%a: i32, %b: i32) -> i32 {
  %two = arith.constant 2 : i32
  %sum = arith.addi %a, %b    : i32
  %mul = arith.muli %sum, %two : i32
  return %mul : i32
}
EOF

cat > test/pipeline.mlir << 'EOF'
func.func @pipeline_demo(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %two  = arith.constant 2 : i32
  %sum  = arith.addi %a, %b    : i32
  %tmp  = arith.addi %sum, %zero : i32
  %mul  = arith.muli %tmp, %two  : i32
  return %mul : i32
}
EOF
```

---

## 13. Configure and build

```bash
mkdir -p build && cd build
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja
```

Expected output (abbreviated):
```
[1/4]  Generating include/Passes.h.inc
[2/4]  Building CXX object lib/...CountOps.cpp.o
[3/4]  Building CXX object lib/...FoldAddZero.cpp.o
...
[N/N]  Linking CXX executable tools/learn-opt
```

The binary is at `build/tools/learn-opt`.

---

## 14. Run the passes

Go back to the project root:

```bash
cd ..   # back to learn-mlir-pass/
```

**Pass 1 — count ops:**
```bash
./build/tools/learn-opt --count-ops test/count_ops.mlir
```
Expected:
```
=== CountOps: my_func ===
  arith.addi: 2
  arith.constant: 2
  arith.muli: 1
  func.func: 1
  func.return: 1
```

**Pass 2 — fold addi x, 0:**
```bash
./build/tools/learn-opt --fold-add-zero test/fold_add_zero.mlir
```
The `addi %mul, %zero` line disappears from the output IR, and `return %add0`
becomes `return %mul`.

**Pass 3 — replace muli x, 2:**
```bash
./build/tools/learn-opt --mul-to-add test/mul_to_add.mlir
```
`arith.muli %0, %c2_i32` becomes `arith.addi %0, %0`.

**Full pipeline — all three passes + before/after counts:**
```bash
./build/tools/learn-opt \
  --count-ops --fold-add-zero --mul-to-add --count-ops \
  test/pipeline.mlir
```
The first `--count-ops` shows 2 `arith.addi` + 1 `arith.muli` + 2 constants.
The second shows 2 `arith.addi` + 1 constant — the `+ 0` and `* 2` are gone.

---

## 15. Debugging commands

```bash
# Print IR after every pass:
./build/tools/learn-opt --mlir-print-ir-after-all \
  --fold-add-zero test/fold_add_zero.mlir

# Verify IR structure after every pass (catches dominance/type errors early):
./build/tools/learn-opt --verify-each \
  --fold-add-zero test/fold_add_zero.mlir

# Print IR when the pass fails:
./build/tools/learn-opt --mlir-print-ir-after-failure \
  --fold-add-zero test/fold_add_zero.mlir
```

Inside a pass, `op->dump()` prints the op to stderr at any point — useful
during development.

---

## 16. Final file tree

After following all steps, your directory looks like this:

```
learn-mlir-pass/
├── CMakeLists.txt
├── include/
│   ├── CMakeLists.txt
│   ├── Passes.td
│   └── Passes.h
├── lib/
│   ├── CMakeLists.txt
│   ├── CountOps.cpp
│   ├── FoldAddZero.cpp
│   └── MulToAdd.cpp
├── tools/
│   ├── CMakeLists.txt
│   └── tutorial-opt.cpp
├── test/
│   ├── count_ops.mlir
│   ├── fold_add_zero.mlir
│   ├── mul_to_add.mlir
│   └── pipeline.mlir
└── build/
    ├── include/
    │   └── Passes.h.inc    ← generated by mlir-tblgen, do not edit
    └── tools/
        └── learn-opt       ← the binary
```

---

## What to try next

- **Add a pass option**: in `Passes.td`, add
  `Option<"foldLhs", "fold-lhs", "bool", "false", "Also fold addi 0, x">`.
  Access it as `foldLhs` inside `runOnOperation()`.

- **Add a second pattern to FoldAddZero**: create `FoldAddZeroLhs` that
  matches the `addi 0, %x` form and add it to the same `RewritePatternSet`.

- **Add a new pass from scratch**: copy the pattern from any of the three
  passes — declare in `Passes.td`, add factory to `Passes.h`, create the
  `.cpp`, add the filename to `lib/CMakeLists.txt`.

- **Inspect the generated header**: `cat build/include/Passes.h.inc` — read
  what `mlir-tblgen` produced and match it against the `#define` guards
  explained in Step 5.

---

---

# Part 2: ModuleOp passes

All passes so far have `"mlir::func::FuncOp"` as their anchor — each
invocation sees exactly one function body.  Some tasks require a wider view:

| Need | Anchor |
|------|--------|
| Optimise a single function | `func::FuncOp` |
| Cross-function analysis (call graph, dead-code) | `ModuleOp` |
| Whole-program constant propagation | `ModuleOp` |
| Rename / erase / add functions | `ModuleOp` |

When the anchor is `mlir::ModuleOp`, `getOperation()` returns the root
`ModuleOp` and you can walk every `func::FuncOp` inside it. The pass still
plugs into the same pipeline — only the anchor type changes.

We will add two passes:

| Pass flag | What it does |
|-----------|-------------|
| `--module-stats` | Read-only: print op count per function + module totals |
| `--dead-func-elim` | Write: erase private functions that are never called |

---

## 17. Extend `include/Passes.td`

Open `include/Passes.td` and add the following block **before** the final
`#endif` line:

```tablegen
// ── ModuleOp passes ────────────────────────────────────────────────────────
// Anchor is mlir::ModuleOp — getOperation() returns the whole module,
// giving access to every FuncOp and the symbol table.

def ModuleStatsPass : Pass<"module-stats", "mlir::ModuleOp"> {
  let summary = "Print op count per function across the whole module";
}

def DeadFuncElimPass : Pass<"dead-func-elim", "mlir::ModuleOp"> {
  let summary = "Erase private functions that are never called";
  let dependentDialects = ["mlir::func::FuncDialect"];
}
```

**What changes with `"mlir::ModuleOp"` as the anchor:**

- `getOperation()` now returns a `ModuleOp` instead of a `FuncOp`.
- The generated base class becomes `impl::ModuleStatsPassBase<T>` inheriting
  from `OperationPass<ModuleOp>`.
- To iterate functions you must explicitly walk for `func::FuncOp` children —
  the pass framework no longer does it for you.
- `dependentDialects` is still only needed for dialects whose ops your pass
  **creates**, not reads. `DeadFuncElimPass` reads `func::CallOp` and erases
  `func::FuncOp` — it doesn't create any new ops — but the `FuncDialect`
  entry is required so its ops are registered before the pass runs.

---

## 18. Extend `include/Passes.h`

Add two factory declarations at the bottom of the `mlir::learn` namespace,
alongside the existing `FuncOp` ones:

```cpp
// ModuleOp passes — anchor is the whole module, not a single function.
std::unique_ptr<OperationPass<ModuleOp>> createModuleStatsPassPass();
std::unique_ptr<OperationPass<ModuleOp>> createDeadFuncElimPassPass();
```

The `ModuleOp` type is already in scope through the existing `#include
"mlir/Pass/Pass.h"` in `Passes.h` — no extra include needed.

---

## 19. `lib/ModuleStats.cpp` — nested walk over functions

```bash
cat > lib/ModuleStats.cpp << 'EOF'
#include "Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::learn {

#define GEN_PASS_DEF_MODULESTATSPASS
#include "Passes.h.inc"

namespace {

struct ModuleStatsPass : public impl::ModuleStatsPassBase<ModuleStatsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    unsigned totalFuncs = 0;
    unsigned totalOps   = 0;
    llvm::outs() << "=== module-stats ===\n";

    // Outer walk visits each FuncOp once; inner walk counts ops inside it.
    module.walk([&](func::FuncOp func) {
      llvm::StringMap<unsigned> counts;
      func.walk([&](Operation *op) {
        counts[op->getName().getStringRef()]++;
        totalOps++;
      });

      llvm::outs() << "  @" << func.getName() << ":\n";
      for (auto &[name, count] : counts)
        llvm::outs() << "    " << name << " x" << count << "\n";

      totalFuncs++;
    });

    llvm::outs() << "  ---\n";
    llvm::outs() << "  functions: " << totalFuncs
                 << "  total ops: " << totalOps << "\n";
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createModuleStatsPassPass() {
  return std::make_unique<ModuleStatsPass>();
}

} // namespace mlir::learn
EOF
```

**Why two nested `walk` calls?**

`module.walk([&](Operation *op){ ... })` would visit *every* op in the module
— including the `func.func` containers themselves, their blocks, and all
nested regions.  By typing the outer lambda as `func::FuncOp` we get exactly
one callback per function, with the function's identity available via
`func.getName()`.  The inner `func.walk` then counts only the ops that belong
to that one function.

---

## 20. `lib/DeadFuncElim.cpp` — collect-then-erase at module scope

```bash
cat > lib/DeadFuncElim.cpp << 'EOF'
#include "Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::learn {

#define GEN_PASS_DEF_DEADFUNCELIMPASS
#include "Passes.h.inc"

namespace {

struct DeadFuncElimPass : public impl::DeadFuncElimPassBase<DeadFuncElimPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Pass 1: record every callee name appearing in a call op.
    llvm::DenseSet<StringRef> calledNames;
    module.walk([&](func::CallOp call) {
      calledNames.insert(call.getCallee());
    });

    // Pass 2: collect functions that are private and never called.
    // Never erase public functions — they may be entry points from outside.
    llvm::SmallVector<func::FuncOp> toErase;
    module.walk([&](func::FuncOp func) {
      if (func.isPublic())
        return;
      if (calledNames.count(func.getName()))
        return;
      toErase.push_back(func);
    });

    // Pass 3: erase after walking — safe because iteration is finished.
    for (func::FuncOp func : toErase) {
      llvm::outs() << "dead-func-elim: erasing @" << func.getName() << "\n";
      func.erase();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createDeadFuncElimPassPass() {
  return std::make_unique<DeadFuncElimPass>();
}

} // namespace mlir::learn
EOF
```

**Three key concepts introduced here:**

1. **`func::CallOp::getCallee()`** returns the callee symbol name as a
   `StringRef` — the text between `@` and `(` in `func.call @helper(...)`.

2. **`func::FuncOp::isPublic()`** checks the linkage attribute.  A function
   is public when it has no `private` keyword; it may be called from other
   translation units after linking so we must not erase it.

3. **Collect-then-erase pattern** — erasing an op while `walk()` is
   iterating the same region is undefined behaviour.  Collecting candidates
   into a `SmallVector` first, then erasing in a separate loop, is the
   standard safe pattern (same technique used in `OptMulToSum.cpp`).

---

## 21. Update `lib/CMakeLists.txt`

Add the two new source files to the `add_mlir_library` call:

```cmake
add_mlir_library(LearnPasses
  CountOps.cpp
  FoldAddZero.cpp
  MulToAdd.cpp
  ModuleStats.cpp        # ← new
  DeadFuncElim.cpp       # ← new

  DEPENDS
    LearnPassesIncGen

  LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRPass
    MLIRTransforms
    MLIRTransformUtils
    MLIRIR
)
```

Every `.cpp` file in `lib/` must be listed here; CMake will error on
unlisted files.

---

## 22. Test files

```bash
cat > test/module_stats.mlir << 'EOF'
// RUN: learn-opt --module-stats %s | FileCheck %s
// CHECK: === module-stats ===
// CHECK: @add
// CHECK: @mul_by_two
// CHECK: @main
// CHECK: functions: 3

func.func @add(%a: i32, %b: i32) -> i32 {
  %r = arith.addi %a, %b : i32
  return %r : i32
}

func.func @mul_by_two(%x: i32) -> i32 {
  %two = arith.constant 2 : i32
  %r   = arith.muli %x, %two : i32
  return %r : i32
}

func.func @main(%a: i32, %b: i32) -> i32 {
  %s = func.call @add(%a, %b) : (i32, i32) -> i32
  %r = func.call @mul_by_two(%s) : (i32) -> i32
  return %r : i32
}
EOF
```

```bash
cat > test/dead_func.mlir << 'EOF'
// RUN: learn-opt --dead-func-elim %s | FileCheck %s
// CHECK: dead-func-elim: erasing @unused
// CHECK-NOT: func.func private @unused
// CHECK: func.func private @helper

// @helper is called from @main — must survive.
func.func private @helper(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %r  = arith.addi %x, %c1 : i32
  return %r : i32
}

// @unused is private and never called — must be erased.
func.func private @unused(%x: i32) -> i32 {
  %c99 = arith.constant 99 : i32
  return %c99 : i32
}

// @main is public — must survive even without being called.
func.func @main(%x: i32) -> i32 {
  %r = func.call @helper(%x) : (i32) -> i32
  return %r : i32
}
EOF
```

---

## 23. Rebuild

No CMake reconfigure is needed — the existing build tree picks up the new
`.cpp` files automatically because CMake re-runs when `CMakeLists.txt` changes.

```bash
cd build
ninja
cd ..
```

---

## 24. Run the new passes

**Module stats — see all functions at once:**
```bash
./build/tools/learn-opt --module-stats test/module_stats.mlir
```

Expected output:
```
=== module-stats ===
  @add:
    arith.addi x1
    func.return x1
  @mul_by_two:
    arith.constant x1
    arith.muli x1
    func.return x1
  @main:
    func.call x2
    func.return x1
  ---
  functions: 3  total ops: 9
```

**Dead function elimination:**
```bash
./build/tools/learn-opt --dead-func-elim test/dead_func.mlir
```

Expected stderr / stdout:
```
dead-func-elim: erasing @unused
```

The output IR contains `@helper` and `@main` but no `@unused`.

**Verify with `--mlir-print-ir-after-all`:**
```bash
./build/tools/learn-opt --mlir-print-ir-after-all \
  --dead-func-elim test/dead_func.mlir
```

This prints the module IR after every pass so you can see exactly what was
removed.

**Chain a FuncOp pass with a ModuleOp pass in one pipeline:**
```bash
./build/tools/learn-opt \
  --module-stats --mul-to-add --dead-func-elim --module-stats \
  test/module_stats.mlir
```

The pass manager runs passes in order regardless of anchor type — it schedules
`--mul-to-add` (FuncOp) across all functions, and the `--module-stats` /
`--dead-func-elim` (ModuleOp) at the module level.

---

## 25. Updated file tree

```
learn-mlir-pass/
├── CMakeLists.txt
├── include/
│   ├── CMakeLists.txt
│   ├── Passes.td          ← +2 ModuleOp pass defs
│   └── Passes.h           ← +2 factory declarations
├── lib/
│   ├── CMakeLists.txt     ← +2 source file entries
│   ├── CountOps.cpp
│   ├── FoldAddZero.cpp
│   ├── MulToAdd.cpp
│   ├── ModuleStats.cpp    ← new
│   └── DeadFuncElim.cpp   ← new
├── tools/
│   ├── CMakeLists.txt
│   └── tutorial-opt.cpp
├── test/
│   ├── count_ops.mlir
│   ├── fold_add_zero.mlir
│   ├── mul_to_add.mlir
│   ├── pipeline.mlir
│   ├── module_stats.mlir  ← new
│   └── dead_func.mlir     ← new
└── build/
    ├── include/
    │   └── Passes.h.inc
    └── tools/
        └── learn-opt
```

---

## FuncOp vs ModuleOp — summary table

| | FuncOp pass | ModuleOp pass |
|---|---|---|
| `getOperation()` returns | `func::FuncOp` | `ModuleOp` |
| Sees | one function | entire file |
| To iterate functions | implicit (you *are* the function) | `module.walk<func::FuncOp>(...)` |
| Can erase a function | no (you would erase yourself) | yes — collect then erase |
| Can add a new function | no | yes — `OpBuilder(module.getBody(), ...)` |
| Typical use | peephole opts, local analysis | DCE, inlining, call-graph passes |

---

---

# Part 3: Defining a Custom Dialect

All previous work used dialects that MLIR already provides (`arith`, `func`).
This part shows how to define your **own** dialect with custom ops, and then
write a **lowering pass** that converts those ops into existing standard ones.

The dialect we build is called `calc`. It has three ops:

| Op | Syntax | Lowers to |
|----|--------|-----------|
| `calc.const` | `%c = calc.const 42` | `arith.constant 42 : i32` |
| `calc.add`   | `%r = calc.add %a, %b : i32` | `arith.addi %a, %b : i32` |
| `calc.mul`   | `%r = calc.mul %a, %b : i32` | `arith.muli %a, %b : i32` |

This is the classic **Toy → standard** pattern used in real compilers:
define a high-level dialect that matches your source language, lower it to
a target dialect the back-end already knows.

**New concepts introduced:**

| Concept | Where it appears |
|---------|-----------------|
| `Dialect` TableGen record | `CalcDialect.td` |
| `Op` TableGen record (`arguments`, `results`, `assemblyFormat`) | `CalcDialect.td` |
| Four generated `.h.inc` / `.cpp.inc` files per dialect | `include/Calc/` |
| `CalcDialect::initialize()` — op registration | `CalcDialect.cpp` |
| `ConversionTarget` + `applyPartialConversion` | `LowerCalcToArith.cpp` |

---

## 26. Create the new subdirectories

```bash
mkdir -p include/Calc lib/Calc
```

Your tree now has two new empty folders:
```
include/Calc/
lib/Calc/
```

---

## 27. `include/Calc/CalcDialect.td` — dialect + op definitions

```bash
cat > include/Calc/CalcDialect.td << 'EOF'
#ifndef CALC_DIALECT_TD
#define CALC_DIALECT_TD

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

def CalcDialect : Dialect {
  let name        = "calc";          // prefix used in .mlir files: calc.add
  let summary     = "Simple calculator dialect for learning";
  let cppNamespace = "::mlir::calc"; // C++ namespace for all generated classes
}

//===----------------------------------------------------------------------===//
// Op base class — shorthand so every op inherits CalcDialect
//===----------------------------------------------------------------------===//

class Calc_Op<string mnemonic, list<Trait> traits = []>
    : Op<CalcDialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Ops
//===----------------------------------------------------------------------===//

def Calc_ConstOp : Calc_Op<"const"> {
  let summary = "i32 integer constant";
  let arguments = (ins I32Attr:$value);    // attribute, not an SSA operand
  let results   = (outs I32:$result);
  let assemblyFormat = "$value attr-dict"; // prints: calc.const 42  (type inferred)
}

def Calc_AddOp : Calc_Op<"add"> {
  let summary = "Add two i32 values";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results   = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs `:` type($result) attr-dict";
}

def Calc_MulOp : Calc_Op<"mul"> {
  let summary = "Multiply two i32 values";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results   = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs `:` type($result) attr-dict";
}

#endif // CALC_DIALECT_TD
EOF
```

**Key TableGen concepts:**

- **`Dialect` record** — sets `name` (the text prefix in `.mlir` files),
  `cppNamespace` (the C++ namespace), and `summary`.
  `mlir-tblgen` reads this to generate the `CalcDialect` C++ class.

- **`Op<Dialect, "mnemonic", [traits]>`** — declares one op.
  `"mnemonic"` is the part after the dot: `calc.add` → mnemonic `"add"`.

- **`arguments`** — what the op consumes.
  `I32` is a type constraint for an SSA *value* (operand).
  `I32Attr` is a type constraint for a compile-time *attribute*.
  The name after `:$` becomes the C++ accessor: `op.getLhs()`, `op.getValue()`.

- **`results`** — what the op produces. `I32:$result` → `op.getResult()`.

- **`assemblyFormat`** — declarative grammar for the text printer/parser.
  Writing this avoids implementing `print()`/`parse()` by hand.
  The tablegen tool generates both from this string.

- **`Pure`** / **`Commutative`** — optional optimization traits that need
  `mlir/Interfaces/SideEffectInterfaces.td`. Omitted here to keep the
  include list minimal; add them once the dialect builds cleanly.

---

## 28. `include/Calc/CMakeLists.txt` — four tablegen invocations

```bash
cat > include/Calc/CMakeLists.txt << 'EOF'
set(LLVM_TARGET_DEFINITIONS CalcDialect.td)

# Dialect class declaration  →  CalcDialect.h.inc
mlir_tablegen(CalcDialect.h.inc   --gen-dialect-decls)
# Op class declarations      →  CalcOps.h.inc
mlir_tablegen(CalcOps.h.inc       --gen-op-decls)
# Dialect constructor body   →  CalcDialect.cpp.inc
mlir_tablegen(CalcDialect.cpp.inc --gen-dialect-defs)
# Op method bodies           →  CalcOps.cpp.inc
mlir_tablegen(CalcOps.cpp.inc     --gen-op-defs)

add_public_tablegen_target(CalcDialectIncGen)
EOF
```

**Why four files instead of one?**

A pass dialect uses a single `--gen-pass-decls` invocation because passes
have a uniform structure. Ops are more complex — dialect infrastructure
(constructor, namespace, type ID) is separate from op logic (verifiers,
printers, builders). Keeping them in separate files lets you include only
what each translation unit needs:

| File | Included in |
|------|------------|
| `CalcDialect.h.inc` | `CalcDialect.h` (public header) |
| `CalcOps.h.inc` | `CalcDialect.h` (public header) |
| `CalcDialect.cpp.inc` | `CalcDialect.cpp` (implementation) |
| `CalcOps.cpp.inc` | `CalcDialect.cpp` (implementation) |

All four land in `build/include/Calc/` — the same directory that
`include_directories(${CMAKE_BINARY_DIR}/include)` in the root CMakeLists
already exposes.

---

## 29. `include/Calc/CalcDialect.h` — the public header

```bash
cat > include/Calc/CalcDialect.h << 'EOF'
#pragma once

// The generated CalcOps.h.inc references BytecodeOpInterface, Builder, and
// OpAsmParser — include them before the generated code.
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

// CalcDialect class declaration (generated by --gen-dialect-decls)
#include "Calc/CalcDialect.h.inc"

// Op classes: calc::ConstOp, calc::AddOp, calc::MulOp
// The GET_OP_CLASSES guard selects the class-declaration section.
#define GET_OP_CLASSES
#include "Calc/CalcOps.h.inc"
EOF
```

This is the only file other translation units include. Everything generated
lives behind the two `#include` lines; users of `CalcDialect.h` never
reference `.h.inc` files directly.

---

## 30. `lib/Calc/CalcDialect.cpp` — dialect implementation

```bash
cat > lib/Calc/CalcDialect.cpp << 'EOF'
#include "Calc/CalcDialect.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::calc;

// Dialect constructor + getDialectNamespace() (generated by --gen-dialect-defs)
#include "Calc/CalcDialect.cpp.inc"

// Op method bodies: builders, verifiers, printers (generated by --gen-op-defs)
#define GET_OP_CLASSES
#include "Calc/CalcOps.cpp.inc"

// initialize() is called by the generated constructor.
// It registers every op so the parser recognises "calc.add" etc.
void CalcDialect::initialize() {
  addOperations<ConstOp, AddOp, MulOp>();
}
EOF
```

**The two-phase include pattern:**

The `.h.inc` / `.cpp.inc` split mirrors how a normal C++ library works:
`.h.inc` = declarations you share (in the public header), `.cpp.inc` =
definitions you compile once (in a single `.cpp`). If you included `.cpp.inc`
in a header, every translation unit would define the same method bodies →
ODR violation.

**`initialize()`** — the generated constructor calls this. It is the one
method you *must* implement yourself. Every op listed here gets registered
with the dialect, so `mlir-opt` can parse `calc.add`, `calc.mul`, etc.

---

## 31. `lib/Calc/CMakeLists.txt` — CalcDialect library

```bash
cat > lib/Calc/CMakeLists.txt << 'EOF'
add_mlir_library(CalcDialect
  CalcDialect.cpp

  DEPENDS
    CalcDialectIncGen     # ensures all four .h.inc/.cpp.inc exist before compile

  LINK_LIBS PUBLIC
    MLIRIR                # core IR (Operation, Value, Type, Attribute, ...)
    MLIRSupport           # llvm::StringRef, SmallVector, etc.
)
EOF
```

---

## 32. Wire the new subdirectories into the parent CMakeLists files

**`include/CMakeLists.txt`** — add `add_subdirectory(Calc)` at the top:

```cmake
add_subdirectory(Calc)          # ← add this line

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc --gen-pass-decls -name learn)
add_public_tablegen_target(LearnPassesIncGen)
```

**`lib/CMakeLists.txt`** — add `add_subdirectory(Calc)` before the library,
`LowerCalcToArith.cpp` to the source list, and `CalcDialect` to `LINK_LIBS`:

```cmake
add_subdirectory(Calc)          # ← add this line

add_mlir_library(LearnPasses
  CountOps.cpp
  FoldZeroAdd.cpp
  ZeroSumOpt.cpp
  OptMulToSum.cpp
  ModuleStats.cpp
  DeadFuncElim.cpp
  LowerCalcToArith.cpp          # ← add this line

  DEPENDS
    LearnPassesIncGen

  LINK_LIBS PUBLIC
    CalcDialect                 # ← add this line
    MLIRPass
    MLIRArithDialect
    MLIRFuncDialect
    MLIRTransforms
    MLIRTransformUtils
    MLIRIR
)
```

---

## 33. Add `LowerCalcToArithPass` to `include/Passes.td`

Add this block before the `#endif` in `include/Passes.td`:

```tablegen
// ── Dialect lowering ────────────────────────────────────────────────────────

def LowerCalcToArithPass : Pass<"lower-calc-to-arith", "mlir::func::FuncOp"> {
  let summary = "Lower calc dialect ops to arith dialect";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
```

The anchor is `func::FuncOp` — the pass converts every `calc` op it finds
inside each function. `dependentDialects` lists `ArithDialect` because the
pass *creates* `arith` ops; the `calc` dialect is already loaded (the input
IR uses it) so it does not need to be listed.

---

## 34. Add the factory declaration to `include/Passes.h`

Add this line alongside the other `FuncOp` factory declarations:

```cpp
std::unique_ptr<OperationPass<func::FuncOp>> createLowerCalcToArithPassPass();
```

---

## 35. `lib/LowerCalcToArith.cpp` — the lowering pass

```bash
cat > lib/LowerCalcToArith.cpp << 'EOF'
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

// One pattern per calc op — each replaces the calc op with its arith equivalent.

struct LowerConst : public OpRewritePattern<calc::ConstOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(calc::ConstOp op,
                                PatternRewriter &rewriter) const override {
    // getValue() returns int32_t; getValueAttr() returns the IntegerAttr.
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

    // Tell the conversion framework what is legal after the pass.
    ConversionTarget target(getContext());
    target.addLegalDialect<arith::ArithDialect, func::FuncDialect>();
    target.addIllegalDialect<calc::CalcDialect>(); // every calc op must go

    RewritePatternSet patterns(&getContext());
    patterns.add<LowerConst, LowerAdd, LowerMul>(&getContext());

    // applyPartialConversion fails if any illegal op remains after patterns.
    if (failed(applyPartialConversion(func, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createLowerCalcToArithPassPass() {
  return std::make_unique<LowerCalcToArithPass>();
}

} // namespace mlir::learn
EOF
```

**`ConversionTarget` explained:**

```
target.addLegalDialect<arith::ArithDialect, func::FuncDialect>()
  → ops from these dialects are allowed to remain in the output IR

target.addIllegalDialect<calc::CalcDialect>()
  → any calc op remaining after all patterns = conversion failure
```

`applyPartialConversion` runs all patterns until a fixed point, then
checks whether any illegal ops survive. If one does (e.g. you forgot a
pattern for `calc.mul`), the pass fails loudly rather than silently
producing invalid IR. This is safer than `applyPatternsGreedily` for
dialect lowering.

**`replaceOpWithNewOp<T>`** atomically:
1. Creates the new op at the same insertion point
2. Replaces all uses of the old op's results with the new op's results
3. Erases the old op

---

## 36. Register `CalcDialect` in the driver

Open `tools/LearnPasses-opt.cpp` and make two additions:

```cpp
// Add this include at the top, after the existing includes:
#include "Calc/CalcDialect.h"
```

```cpp
// Add mlir::calc::CalcDialect to the registry.insert<...> call:
registry.insert<mlir::arith::ArithDialect,
                mlir::func::FuncDialect,
                mlir::calc::CalcDialect>();  // ← add this
```

The driver must register every dialect whose ops may appear in input files.
Without this, the parser rejects `calc.add` with "no dialect registered for
prefix 'calc'".

---

## 37. `test/calc_lower.mlir` — test file

```bash
cat > test/calc_lower.mlir << 'EOF'
// Input: a function written entirely in the calc dialect.
// After --lower-calc-to-arith every calc op should be gone.
//
// Run:
//   ./build/tools/learn-opt --lower-calc-to-arith test/calc_lower.mlir
//
// Chain with count-ops to verify no calc ops remain:
//   ./build/tools/learn-opt --lower-calc-to-arith --count-ops test/calc_lower.mlir

func.func @compute(%a: i32, %b: i32) -> i32 {
  %c2  = calc.const 2        
  %sum = calc.add %a, %b : i32
  %res = calc.mul %sum, %c2 : i32
  return %res : i32
}
EOF
```

> **Note on `calc.const` syntax:** `I32Attr` in declarative assembly format
> is parsed with the result type as implicit context — it prints and parses
> just the integer value (`2`), not `2 : i32`. The `: i32` suffix only
> appears for attributes written in the generic `attr-dict` form.

---

## 38. Configure and rebuild

The new subdirectories mean CMake must re-scan before building:

```bash
cmake -B build -S . \
  -DMLIR_DIR=/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/mlir \
  -DLLVM_DIR=/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build
```

---

## 39. Run the lowering pass

**Lower calc to arith:**
```bash
./build/tools/learn-opt --lower-calc-to-arith test/calc_lower.mlir
```

Expected output IR — all `calc.*` ops replaced by `arith.*`:
```mlir
func.func @compute(%arg0: i32, %arg1: i32) -> i32 {
  %c2_i32 = arith.constant 2 : i32
  %0 = arith.addi %arg0, %arg1 : i32
  %1 = arith.muli %0, %c2_i32 : i32
  return %1 : i32
}
```

**Verify no calc ops survive (count-ops should show none):**
```bash
./build/tools/learn-opt --lower-calc-to-arith --count-ops test/calc_lower.mlir
```

The `count-ops` output should list only `arith.*` and `func.*` ops — no
`calc.*` entries.

**Chain with the mul-to-add optimisation from Part 1:**
```bash
./build/tools/learn-opt \
  --lower-calc-to-arith --mul-to-add \
  test/calc_lower.mlir
```

Now `arith.muli %0, %c2` becomes `arith.addi %0, %0` — the two passes
compose naturally because they operate on the same arith dialect.

---

## 40. Updated file tree

```
learn-mlir-pass/
├── CMakeLists.txt
├── include/
│   ├── CMakeLists.txt          ← +add_subdirectory(Calc)
│   ├── Passes.td               ← +LowerCalcToArithPass
│   ├── Passes.h                ← +factory declaration
│   └── Calc/                   ← new
│       ├── CMakeLists.txt
│       ├── CalcDialect.td
│       └── CalcDialect.h
├── lib/
│   ├── CMakeLists.txt          ← +add_subdirectory(Calc), +LowerCalcToArith.cpp, +CalcDialect dep
│   ├── CountOps.cpp
│   ├── FoldAddZero.cpp
│   ├── MulToAdd.cpp
│   ├── ModuleStats.cpp
│   ├── DeadFuncElim.cpp
│   ├── LowerCalcToArith.cpp    ← new
│   └── Calc/                   ← new
│       ├── CMakeLists.txt
│       └── CalcDialect.cpp
├── tools/
│   ├── CMakeLists.txt
│   └── tutorial-opt.cpp        ← +CalcDialect include + registry
├── test/
│   ├── ...existing tests...
│   └── calc_lower.mlir         ← new
└── build/
    └── include/
        └── Calc/               ← generated by tblgen, do not edit
            ├── CalcDialect.h.inc
            ├── CalcOps.h.inc
            ├── CalcDialect.cpp.inc
            └── CalcOps.cpp.inc
```

---

## Passes vs Dialects — what each layer owns

```
CalcDialect.td     defines the language  (what ops exist, their types, syntax)
CalcDialect.cpp    boots the runtime     (registers ops so the parser finds them)
LowerCalcToArith   defines a translation (maps calc ops → arith ops 1-to-1)
```

A dialect is just a named collection of ops. It carries no semantics by
itself — semantics come from passes that interpret or transform those ops.
This separation lets you swap back-ends: you could write
`LowerCalcToLLVM.cpp` later that targets LLVM IR instead of arith, reusing
the same `CalcDialect.td` unchanged.
