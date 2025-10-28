cmake_minimum_required(VERSION 3.20)
project(gpu_cv_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)

# ---- CPU-only option (default ON on macOS) ----
option(CPU_ONLY "Build without CUDA and run CPU fallbacks" OFF)
if(APPLE)
  set(CPU_ONLY ON)
endif()

find_package(OpenCV REQUIRED core imgproc highgui)

if (CPU_ONLY)
  message(STATUS "Building in CPU_ONLY mode")
  add_executable(gpu_cv
    src/main.cpp
    src/kernels_cpu.cpp      # << add this file (below)
    src/timers.cpp
    src/cifar10_loader.cpp
  )
  target_compile_definitions(gpu_cv PRIVATE CPU_ONLY=1)
else()
  # CUDA build (unchanged)
  set(CMAKE_CUDA_ARCHITECTURES 75;80;86;89;90)
  add_executable(gpu_cv
    src/main.cpp
    src/kernels.cu
    src/timers.cpp
    src/cifar10_loader.cpp
  )
  target_compile_options(gpu_cv PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo -Xptxas=-v>
  )
endif()

target_include_directories(gpu_cv PRIVATE include)
target_link_libraries(gpu_cv PRIVATE ${OpenCV_LIBS})
