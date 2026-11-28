cmake_minimum_required(VERSION 3.24)

# Build for the GPU in this machine unless told otherwise,
# e.g. -DCMAKE_CUDA_ARCHITECTURES=120 for the RTX 50 series.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
# One CUDA runtime, linked statically, so the .exe does not need cudart64_*.dll on PATH.
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

project(cuda_parallel_reduction LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_executable(reduce_bench src/main.cu)
# -lineinfo lets Nsight Compute map metrics back to source lines.
target_compile_options(reduce_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
if(MSVC)
  # CUB/Thrust in CUDA 13.3+ require MSVC's conforming preprocessor and a correct __cplusplus.
  target_compile_options(reduce_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor,/Zc:__cplusplus>)
endif()
target_link_libraries(reduce_bench PRIVATE CUDA::cudart_static)
