#ifndef SRC_ALGORITHM_EXTERNAL_HPP_
#define SRC_ALGORITHM_EXTERNAL_HPP_

#include "common/log.hpp"

#if defined(USE_CUDA)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#if defined(__CUDACC__)
#if (__CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10) >= 11050
#pragma nv_diag_suppress declared_but_not_referenced
#else
#pragma diag_suppress declared_but_not_referenced
#endif
#endif
#endif

namespace Algorithm {

#if defined(USE_CUDA)

// CUDA: use 512 threads per block
constexpr int NumThreads = 512;

// CUDA: number of blocks for threads
inline int GetBlocks(const int N) { return (N + NumThreads - 1) / NumThreads; }

// CUDA: grid stride looping
#define CUDA_KERNEL_LOOP(i, n)                                 \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); \
       i += blockDim.x * gridDim.x)

#define CUDA_CHECK(func)                                      \
  do {                                                        \
    cudaError_t __ret = func;                                 \
    CHECK_EQ(__ret, cudaSuccess)                              \
        << #func << " failed: " << cudaGetErrorString(__ret); \
  } while (0)

#endif

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTERNAL_HPP_
