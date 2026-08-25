add_mlir_library(CalcDialect
  CalcDialect.cpp

  DEPENDS
    CalcDialectIncGen

  LINK_LIBS PUBLIC
    MLIRIR
    MLIRSupport
)
