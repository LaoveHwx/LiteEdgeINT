cmake_minimum_required(VERSION 3.16)
project(LiteEdgeINT_Runtime CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(int8_infer
  src/main.cpp
  src/model_loader.cpp
  src/int8_gemm.cpp
  src/int8_conv.cpp
  src/postprocess.cpp
  src/benchmark.cpp
)

target_include_directories(int8_infer PRIVATE include)
target_compile_options(int8_infer PRIVATE -Wall -Wextra -Wpedantic)
