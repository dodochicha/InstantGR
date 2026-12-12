#pragma once
// Hooks for profiling builds (profile/profile.sh build defines PROFILING):
//  - NVTX ranges, so Nsight Systems shows the program phases on its timeline;
//  - profiling_flush(), called before quick_exit(): quick_exit skips the CUDA shutdown that
//    hands the trace to Nsight, which otherwise loses kernel, memcpy and API records. Stopping
//    the profiler alone was not enough: the nvdla_rank and bsg_chip_rank traces of 2026-12-11
//    still lost their last 2-3 s. So in profiling builds this exits normally and never returns.
// Without PROFILING everything here compiles to nothing, so the README build is unchanged.
#ifdef PROFILING
#include <nvtx3/nvToolsExt.h>
#include <cuda_profiler_api.h>
#include <cstdlib>
struct NvtxScope {
    explicit NvtxScope(const char *name) { nvtxRangePushA(name); }
    ~NvtxScope() { nvtxRangePop(); }
};
#define NVTX_CAT2(a, b) a##b
#define NVTX_CAT(a, b) NVTX_CAT2(a, b)
#define NVTX_RANGE(name) NvtxScope NVTX_CAT(nvtx_scope_, __LINE__)(name)  // until the end of the scope
#define NVTX_PUSH(name) nvtxRangePushA(name)
#define NVTX_POP() nvtxRangePop()
[[noreturn]] inline void profiling_flush() {
    cudaDeviceSynchronize();
    cudaProfilerStop();
    std::exit(0);  // runs the CUDA runtime's shutdown, unlike quick_exit
}
#else
#define NVTX_RANGE(name)
#define NVTX_PUSH(name)
#define NVTX_POP()
inline void profiling_flush() {}
#endif
