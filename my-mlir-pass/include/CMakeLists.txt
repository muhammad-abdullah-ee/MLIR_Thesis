# include/CMakeLists.txt
# Run mlir-tblgen on Passes.td and expose the generated headers.

set(LLVM_TARGET_DEFINITIONS Passes.td)

# Generate Passes.h.inc (pass declarations + base classes).
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Tutorial)

# Make a CMake target that other targets can depend on.
add_public_tablegen_target(TutorialPassesIncGen)
