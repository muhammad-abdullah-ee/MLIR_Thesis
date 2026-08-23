cmake_minimum_required(VERSION 3.20)
project(learn-mlir-pass CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

set(MLIR_DIR "/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/mlir" CACHE PATH "Path to MLIRConfig.cmake")
set(LLVM_DIR "/home/abdulmuha/Thesis/torch-mlir/build/lib/cmake/mlir" CACHE PATH "Path to LLVMConfig.cmake")

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_BINARY_DIR}/include)


add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)