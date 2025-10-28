#pragma once

// On Mac (CPU_ONLY), we won't have CUDA headers.
// Provide a stub cudaStream_t type so the API stays the same.
#ifdef CPU_ONLY
using cudaStream_t = int;  // dummy
#else
#include <cuda_runtime.h>
#endif

// RGB uint8 → Gray uint8
void launch_grayscale_u8(const unsigned char* d_rgb, unsigned char* d_gray, int W, int H, cudaStream_t s=0);

// Generic conv on 1ch float (odd k)
void launch_conv2d_f32(const float* d_in, float* d_out, int W, int H,
                       const float* d_k, int ksz, cudaStream_t s=0);

// Sobel edges: gray u8 → u8
void launch_sobel_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H, cudaStream_t s=0);

// Unsharp: out = clamp(gray + alpha*(gray - blur3(gray)))
void launch_unsharp_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H,
                       float alpha, cudaStream_t s=0);

// Adaptive smoothing (fast bilateral-ish 5x5)
void launch_adaptive_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H,
                        float sigma_spatial, float sigma_intensity, cudaStream_t s=0);
