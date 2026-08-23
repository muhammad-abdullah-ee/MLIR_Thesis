add_mlir_library(LearnPasses
CountOps.cpp
FoldZeroAdd.cpp
ZeroSumOpt.cpp
OptMulToSum.cpp

DEPENDS
LearnPassesIncGen

LINK_LIBS PUBLIC
MLIRPass
MLIRArithDialect
MLIRFuncDialect
MLIRTransforms
MLIRTransformUtils
MLIRIR
)