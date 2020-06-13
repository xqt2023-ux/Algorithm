#ifndef SRC_COMMON_ALLOCATOR_HPP_
#define SRC_COMMON_ALLOCATOR_HPP_

#include "device.hpp"

#include <memory>

namespace Algorithm {

class Allocator {
 public:
  virtual ~Allocator() = default;

  virtual DeviceType device_type() const = 0;

  virtual void* malloc(size_t size, const void* host_ptr) const = 0;

  virtual void read(size_t size, const void* src, void* dst) const = 0;

  virtual void write(size_t size, const void* src, void* dst) const = 0;

  virtual void copy(size_t size, const void* src, void* dst) const = 0;

  virtual void free(void* ptr) const = 0;

  virtual void set_stream(void* stream) = 0;

  virtual void synchronize() = 0;
};

template <DeviceType D>
std::shared_ptr<Allocator> GetAllocator();

}  // namespace Algorithm

#endif  // SRC_COMMON_ALLOCATOR_HPP_
