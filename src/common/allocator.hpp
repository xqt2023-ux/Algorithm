#ifndef SRC_COMMON_ALLOCATOR_HPP
#define SRC_COMMON_ALLOCATOR_HPP

#include "device.hpp"

namespace Algorithm {

template <typename Device>
class Allocator {
 public:
  template <typename T>
  static void *MakeBuffer(size_t size, int align = 1);

  template <typename T>
  static void CopyBuffer(size_t size, const void *src, void *dst);

  template <typename T>
  static void ReleaseBuffer(void *ptr);
};

using CPUAllocator = Allocator<Device::CPU>;
using GPUAllocator = Allocator<Device::GPU>;

}  // namespace Algorithm

#endif  // SRC_COMMON_ALLOCATOR_HPP
