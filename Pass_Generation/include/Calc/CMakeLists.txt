set(LLVM_TARGET_DEFINITIONS CalcDialect.td)

mlir_tablegen(CalcDialect.h.inc   --gen-dialect-decls)
mlir_tablegen(CalcOps.h.inc       --gen-op-decls)
mlir_tablegen(CalcDialect.cpp.inc --gen-dialect-defs)
mlir_tablegen(CalcOps.cpp.inc     --gen-op-defs)

add_public_tablegen_target(CalcDialectIncGen)
