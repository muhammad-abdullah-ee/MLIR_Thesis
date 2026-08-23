import lit.formats
import os

# The name shown in lit's output
config.name = "LearnMLIRPass"

# Use shell-based test format (reads RUN: lines and executes them)
config.test_format = lit.formats.ShTest(True)

# File extensions lit will treat as test files
config.suffixes = [".mlir"]

# Where the test files live (this directory)
config.test_source_root = os.path.dirname(__file__)

# Substitutions: replace %LEARN_OPT% in RUN: lines with the real binary path
config.substitutions.append((
    "%LEARN_OPT%",
    os.path.join(os.path.dirname(__file__), "..", "build", "tools", "learn-opt")
))

# Also expose FileCheck as %FILECHECK%
config.substitutions.append((
    "%FILECHECK%",
    "/home/abdulmuha/Thesis/torch-mlir/build/bin/FileCheck"
))
