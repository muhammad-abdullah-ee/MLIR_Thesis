cmake_minimum_required(VERSION 3.20)
project(MyMLIRPass C CXX)  # C is required by HandleLLVMOptions.cmake

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Point at the MLIR and LLVM build trees ────────────────────────────────────
set(MLIR_DIR  "/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/mlir"
    CACHE PATH "Path to MLIRConfig.cmake")
set(LLVM_DIR  "/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/llvm"
    CACHE PATH "Path to LLVMConfig.cmake")

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

message(STATUS "Using MLIR from: ${MLIR_DIR}")
message(STATUS "MLIR includes:   ${MLIR_INCLUDE_DIRS}")

# ── Pull in MLIR/LLVM CMake helpers (add_mlir_library, mlir_tablegen, …) ──────
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(AddMLIR)
include(AddLLVM)
include(HandleLLVMOptions)   # sets compiler flags to match how MLIR was built

# ── Global include paths ──────────────────────────────────────────────────────
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS})
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
include_directories(${CMAKE_SOURCE_DIR}/include)   # our own headers
include_directories(${CMAKE_BINARY_DIR}/include)   # generated .h.inc files

# ── Subdirectories ────────────────────────────────────────────────────────────
add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
