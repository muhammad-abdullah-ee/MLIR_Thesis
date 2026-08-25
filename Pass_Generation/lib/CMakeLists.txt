add_subdirectory(Calc)

add_mlir_library(LearnPasses
CountOps.cpp
FoldZeroAdd.cpp
ZeroSumOpt.cpp
OptMulToSum.cpp
ModuleStats.cpp
DeadFuncElim.cpp
LowerCalcToArith.cpp

DEPENDS
LearnPassesIncGen

LINK_LIBS PUBLIC
CalcDialect
MLIRPass
MLIRArithDialect
MLIRFuncDialect
MLIRTransforms
MLIRTransformUtils
MLIRIR
)
