add_llvm_executable(learn-opt LearnPasses-opt.cpp)

target_link_libraries(learn-opt PRIVATE
LearnPasses
MLIROptLib
MLIRArithDialect
MLIRFuncDialect
MLIRPass
MLIRIR
MLIRSupport
)