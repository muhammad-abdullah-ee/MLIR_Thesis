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
