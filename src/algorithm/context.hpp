#ifndef SRC_ALGORITHM_CONTEXT_HPP_
#define SRC_ALGORITHM_CONTEXT_HPP_

#include "allocator.hpp"

#include <memory>

namespace Algorithm {

enum class DeviceType { kCPU, kGPU };

class IContext {
 public:
  virtual ~IContext() = default;

  virtual IAllocator* allocator() const = 0;

  virtual DeviceType device_type() const = 0;
  virtual int device_id() const = 0;

  virtual void switch_device() = 0;
  virtual void synchronize() = 0;

  virtual void* stream() const { return nullptr; }
};

template <DeviceType D>
std::shared_ptr<IContext> CreateContext(const Argument& argument);

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_CONTEXT_HPP_
