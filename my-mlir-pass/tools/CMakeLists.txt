# tools/CMakeLists.txt
# Build the tutorial-opt driver binary.

add_llvm_executable(tutorial-opt tutorial-opt.cpp)

target_link_libraries(tutorial-opt PRIVATE
  TutorialPasses          # our pass library

  # Core MLIR libraries needed by any opt-style driver
  MLIROptLib              # MlirOptMain entry point
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  MLIRSupport
  MLIRIR
)
