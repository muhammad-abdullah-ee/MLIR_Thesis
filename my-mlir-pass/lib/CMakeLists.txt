# lib/CMakeLists.txt

add_mlir_library(TutorialPasses
  CountOps.cpp
  FoldAddZero.cpp
  MulToAdd.cpp
  PassRegistration.cpp

  DEPENDS
    TutorialPassesIncGen      # ensures Passes.h.inc is generated before compilation

  LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRPass
    MLIRTransforms            # applyPatternsAndFoldGreedily
    MLIRTransformUtils
)
