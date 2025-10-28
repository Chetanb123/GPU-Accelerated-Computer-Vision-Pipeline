#pragma once

#ifndef CPU_ONLY
#include <cuda_runtime.h>
struct CudaTimer {
    cudaEvent_t s{}, e{};
    CudaTimer(){ cudaEventCreate(&s); cudaEventCreate(&e); }
    ~CudaTimer(){ cudaEventDestroy(s); cudaEventDestroy(e); }
    void tic(cudaStream_t str=0){ cudaEventRecord(s, str); }
    float toc(cudaStream_t str=0){ cudaEventRecord(e, str); cudaEventSynchronize(e);
        float ms=0; cudaEventElapsedTime(&ms, s, e); return ms; }
};
#else
// CPU_ONLY stub (so code compiles even if included)
using cudaStream_t = int;
struct CudaTimer {
    void tic(cudaStream_t = 0) {}
    float toc(cudaStream_t = 0) { return 0.f; }
};
#endif
