#include "allocator.hpp"

#include <cstring>

namespace Algorithm {

template <typename T>
inline T *align_ptr(T *ptr, int n = sizeof(T)) {
  return (T *)(((size_t)ptr + n - 1) & -n);
}

inline void *fast_malloc(size_t size, int align) {
  auto *u_data = new unsigned char[size + sizeof(void *) + align]();
  unsigned char **a_data = align_ptr((unsigned char **)u_data + 1, align);
  a_data[-1] = u_data;
  return a_data;
}

inline void fast_free(void *ptr) {
  if (ptr != nullptr) {
    unsigned char *u_data = ((unsigned char **)ptr)[-1];
    delete[] u_data;
  }
}

template <>
template <typename T>
void *CPUAllocator::MakeBuffer(size_t size, int align) {
  return fast_malloc(size * sizeof(T), align);
}

template <>
template <typename T>
void CPUAllocator::CopyBuffer(size_t size, const void *src, void *dst) {
  memcpy(dst, src, size * sizeof(T));
}

template <>
template <typename T>
void CPUAllocator::ReleaseBuffer(void *ptr) {
  fast_free(ptr);
}

#define INSTANTIATE_ALLOCATOR(T)                                           \
  template void *CPUAllocator::MakeBuffer<T>(size_t, int);                 \
  template void CPUAllocator::CopyBuffer<T>(size_t, const void *, void *); \
  template void CPUAllocator::ReleaseBuffer<T>(void *);

INSTANTIATE_ALLOCATOR(int)
INSTANTIATE_ALLOCATOR(float)
INSTANTIATE_ALLOCATOR(unsigned char)
#undef INSTANTIATE_BUFFER_OPERATION

}  // namespace Algorithm
