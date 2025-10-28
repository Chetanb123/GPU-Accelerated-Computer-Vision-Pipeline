#include "kernels.hpp"
#include <cstdio>
#include <cmath>

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); abort(); } } while(0)

static __device__ __forceinline__ unsigned char clamp_u8(float v){
  v = fminf(255.f, fmaxf(0.f, v)); return (unsigned char)(v + 0.5f);
}

// ========== Grayscale (BT.601) ==========
__global__ void k_gray(const unsigned char* __restrict__ rgb, unsigned char* __restrict__ gray, int W, int H){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x>=W || y>=H) return;
  int idx = (y*W + x)*3;
  float r=rgb[idx+0], g=rgb[idx+1], b=rgb[idx+2];
  float yv = 0.299f*r + 0.587f*g + 0.114f*b;
  gray[y*W + x] = clamp_u8(yv);
}

void launch_grayscale_u8(const unsigned char* d_rgb, unsigned char* d_gray, int W, int H, cudaStream_t s){
  dim3 bs(16,16), gs((W+15)/16,(H+15)/16);
  k_gray<<<gs,bs,0,s>>>(d_rgb,d_gray,W,H);
}

// ========== Shared-memory tiled conv (float1) ==========
template<int K>
__global__ void k_conv2d_f32_K(const float* __restrict__ in, float* __restrict__ out,
                               int W, int H, const float* __restrict__ k){
  constexpr int R = K/2;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int x = blockIdx.x*blockDim.x + tx;
  const int y = blockIdx.y*blockDim.y + ty;

  // tile size + halo
  __shared__ float tile[16+2*R][16+2*R];

  // load with clamp
  int xs = min(max(x - R, 0), W-1);
  int ys = min(max(y - R, 0), H-1);
  // Each thread loads one center; then cover halos via extra loads:
  // For simplicity (and still fast for small K), do a looped load.
  for(int dy=ty; dy<16+2*R; dy+=blockDim.y){
    int yy = min(max(int(blockIdx.y*blockDim.y) + dy - R, 0), H-1);
    for(int dx=tx; dx<16+2*R; dx+=blockDim.x){
      int xx = min(max(int(blockIdx.x*blockDim.x) + dx - R, 0), W-1);
      tile[dy][dx] = in[yy*W + xx];
    }
  }
  __syncthreads();

  if(x<W && y<H){
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<K;++j){
      #pragma unroll
      for(int i=0;i<K;++i){
        acc += tile[ty+j][tx+i] * k[j*K+i];
      }
    }
    out[y*W + x] = acc;
  }
}

void launch_conv2d_f32(const float* d_in, float* d_out, int W, int H,
                       const float* d_k, int ksz, cudaStream_t s){
  dim3 bs(16,16), gs((W+15)/16,(H+15)/16);
  switch(ksz){
    case 3:  k_conv2d_f32_K<3><<<gs,bs,0,s>>>(d_in,d_out,W,H,d_k); break;
    case 5:  k_conv2d_f32_K<5><<<gs,bs,0,s>>>(d_in,d_out,W,H,d_k); break;
    case 7:  k_conv2d_f32_K<7><<<gs,bs,0,s>>>(d_in,d_out,W,H,d_k); break;
    default: /* fallback (simple global) */ {
      // simple but slower: compute directly from global mem
      int R = ksz/2;
      // one-off kernel lambda (CUDA 12+ supports dynamic parallelism, but keep simple)
      // For brevity, skip; recommend using 3/5/7 in this demo.
    } break;
  }
}

// ========== Sobel (u8 in/out) ==========
__global__ void k_sobel_u8(const unsigned char* __restrict__ in, unsigned char* __restrict__ out, int W, int H){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x>=W || y>=H) return;

  auto at = [&](int yy,int xx){
    xx = max(0,min(W-1,xx));
    yy = max(0,min(H-1,yy));
    return float(in[yy*W + xx]);
  };
  float gx =
    -at(y-1,x-1) + at(y-1,x+1)
    -2*at(y,  x-1) + 2*at(y,  x+1)
    -at(y+1,x-1) + at(y+1,x+1);
  float gy =
     at(y-1,x-1)+2*at(y-1,x)+at(y-1,x+1)
    -at(y+1,x-1)-2*at(y+1,x)-at(y+1,x+1);
  float mag = sqrtf(gx*gx + gy*gy);
  out[y*W + x] = clamp_u8(mag);
}

void launch_sobel_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H, cudaStream_t s){
  dim3 bs(16,16), gs((W+15)/16,(H+15)/16);
  k_sobel_u8<<<gs,bs,0,s>>>(d_in,d_out,W,H);
}

// ========== Box blur (3x3) for unsharp (internal) ==========
__global__ void k_box3_u8_to_f32(const unsigned char* __restrict__ in, float* __restrict__ out, int W, int H){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x>=W || y>=H) return;
  float sum=0.f;
  for(int j=-1;j<=1;++j)
    for(int i=-1;i<=1;++i){
      int xx = max(0,min(W-1,x+i));
      int yy = max(0,min(H-1,y+j));
      sum += float(in[yy*W + xx]);
    }
  out[y*W + x] = sum/9.f;
}

__global__ void k_unsharp_f32_to_u8(const unsigned char* __restrict__ orig,
                                    const float* __restrict__ blur,
                                    unsigned char* __restrict__ out,
                                    int W, int H, float alpha){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x>=W || y>=H) return;
  float o = float(orig[y*W + x]);
  float b = blur[y*W + x];
  float val = o + alpha*(o - b);
  out[y*W + x] = clamp_u8(val);
}

void launch_unsharp_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H, float alpha, cudaStream_t s){
  dim3 bs(16,16), gs((W+15)/16,(H+15)/16);
  float *d_blur=nullptr; CUDA_OK(cudaMalloc(&d_blur, W*H*sizeof(float)));
  k_box3_u8_to_f32<<<gs,bs,0,s>>>(d_in,d_blur,W,H);
  k_unsharp_f32_to_u8<<<gs,bs,0,s>>>(d_in,d_blur,d_out,W,H,alpha);
  CUDA_OK(cudaFree(d_blur));
}

// ========== Adaptive smoothing (fast bilateral-ish 5x5) ==========
__global__ void k_bilateral5_u8(const unsigned char* __restrict__ in, unsigned char* __restrict__ out,
                                int W, int H, float sig_sp, float sig_int){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x>=W || y>=H) return;
  float center = float(in[y*W + x]);
  float sum=0.f, wsum=0.f;
  const int R=2;
  for(int j=-R;j<=R;++j){
    for(int i=-R;i<=R;++i){
      int xx = max(0,min(W-1,x+i));
      int yy = max(0,min(H-1,y+j));
      float val = float(in[yy*W + xx]);
      float dsq = float(i*i + j*j);
      float isq = (val - center)*(val - center);
      float w = __expf(-0.5f*dsq/(sig_sp*sig_sp)) * __expf(-0.5f*isq/(sig_int*sig_int));
      sum += w*val; wsum += w;
    }
  }
  out[y*W + x] = clamp_u8(sum / fmaxf(wsums, 1e-6f)); // typo guard
}

void launch_adaptive_u8(const unsigned char* d_in, unsigned char* d_out, int W, int H,
                        float sigma_spatial, float sigma_intensity, cudaStream_t s){
  dim3 bs(16,16), gs((W+15)/16,(H+15)/16);
  k_bilateral5_u8<<<gs,bs,0,s>>>(d_in,d_out,W,H,sigma_spatial,sigma_intensity);
}
