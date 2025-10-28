# GPU-Accelerated Computer Vision Pipeline
CUDA/C++ + OpenCV pipeline with kernels for **grayscale, Sobel edges, unsharp (sharpen), and adaptive smoothing**.  
Includes a **CPU-only mode** (for macOS or machines without NVIDIA GPUs) that reuses the same API via OpenCV so you can test locally and flip a flag to run on GPU.

## Features
- Shared-memory tiled CUDA convolution (3×3/5×5/7×7)
- Grayscale (BT.601), Sobel edges, unsharp mask, “bilateral-ish” adaptive smoothing
- CPU baselines (OpenCV) + **CUDA event timing**
- Batch mode for CIFAR-10 binary dataset
- Nsight Systems & Compute profiling commands

---

## Repo layout
GPU-Accelerated-Computer-Vision-Pipeline/
├─ CMakeLists.txt
├─ include/
│ ├─ kernels.hpp
│ ├─ timers.hpp
│ └─ cifar10_loader.hpp
├─ src/
│ ├─ main.cpp
│ ├─ kernels.cu # CUDA impl (used when CPU_ONLY=OFF)
│ ├─ kernels_cpu.cpp # CPU fallback impl (used when CPU_ONLY=ON)
│ ├─ timers.cpp
│ └─ cifar10_loader.cpp
├─ data/ # CIFAR-10 binaries and/or test images
├─ scripts/ # helper scripts (optional)
└─ build/ # out-of-tree build dir (generated)




## Prerequisites

### macOS (CPU-only testing)
- Xcode Command Line Tools (for `clang++`)
- OpenCV (e.g., `brew install opencv`)
- CMake ≥ 3.20 (`brew install cmake`)
- *(Optional)* Python 3 if you’ll use the CIFAR downloader script

### Linux/Windows with NVIDIA GPU (CUDA mode)
- CUDA Toolkit 12.x (and NVIDIA driver)
- C++17 compiler, CMake ≥ 3.20
- OpenCV dev libraries (`apt install libopencv-dev` on Ubuntu, or vcpkg on Windows)
- Nsight Systems / Nsight Compute (optional, for profiling)

---

## Build

### macOS (CPU-only mode)
`CPU_ONLY` turns on automatically on Apple platforms.

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
