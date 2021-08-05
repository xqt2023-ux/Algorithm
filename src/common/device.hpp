#ifndef SRC_COMMON_DEVICE_HPP_
#define SRC_COMMON_DEVICE_HPP_

#include "log.hpp"

#if defined(USE_CUDA)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#endif

namespace Algorithm {

enum class DeviceType { kCPU, kGPU };

#if defined(USE_CUDA)

// CUDA: use 512 threads per block
const int NumThreads = 512;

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

#endif  // SRC_COMMON_DEVICE_HPP_
