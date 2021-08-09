#ifndef SRC_ALGORITHM_ALLOCATOR_HPP_
#define SRC_ALGORITHM_ALLOCATOR_HPP_

#include <memory>

namespace Algorithm {

enum class DeviceType { kCPU, kGPU };

class IAllocator {
 public:
  virtual ~IAllocator() = default;

  virtual void* malloc(size_t size) const = 0;

  virtual void read(size_t size, const void* src, void* dst) const = 0;

  virtual void write(size_t size, const void* src, void* dst) const = 0;

  virtual void copy(size_t size, const void* src, void* dst) const = 0;

  virtual void free(void* ptr) const = 0;

  virtual void set_stream(void* stream) = 0;
};

template <DeviceType D>
std::shared_ptr<IAllocator> CreateAllocator();

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_ALLOCATOR_HPP_
