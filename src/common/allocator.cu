#include "allocator.hpp"

namespace Algorithm {

#if defined(USE_CUDA)

template <>
template <typename T>
void *GPUAllocator::MakeBuffer(size_t size, int align) {
  T *device_ptr;
  CUDA_CHECK(cudaMalloc(&device_ptr, size * sizeof(T)));
  return device_ptr;
}

template <>
template <typename T>
void GPUAllocator::CopyBuffer(size_t size, const void *src, void *dst) {
  CUDA_CHECK(cudaMemcpy(dst, src, size * sizeof(T), cudaMemcpyDeviceToDevice));
}

template <>
template <typename T>
void GPUAllocator::ReleaseBuffer(void *ptr) {
  CUDA_CHECK(cudaFree(ptr));
}

#define INSTANTIATE_ALLOCATOR(T)                                           \
  template void *GPUAllocator::MakeBuffer<T>(size_t, int);                 \
  template void GPUAllocator::CopyBuffer<T>(size_t, const void *, void *); \
  template void GPUAllocator::ReleaseBuffer<T>(void *);

INSTANTIATE_ALLOCATOR(int)
INSTANTIATE_ALLOCATOR(float)
INSTANTIATE_ALLOCATOR(unsigned char)
#undef INSTANTIATE_BUFFER_OPERATION

#endif

}  // namespace Algorithm
