#include "context.hpp"

namespace Algorithm {

namespace {

class CPUContext : public IContext {
 public:
  explicit CPUContext(const Argument& argument) {
    device_id_ = argument.GetSingleArgument<int>("device_id", 0);

    allocator_ = CreateAllocator<DeviceType::kCPU>(argument);
  }

  IAllocator* allocator() const override { return allocator_.get(); }

  DeviceType device_type() const override { return DeviceType::kCPU; }

  int device_id() const override { return device_id_; }

  void switch_device() override {}

  void synchronize() override {}

 private:
  int device_id_ = 0;

  std::shared_ptr<IAllocator> allocator_ = nullptr;
};

}  // namespace

template <>
std::shared_ptr<IContext> CreateContext<DeviceType::kCPU>(
    const Argument& argument) {
  return std::make_shared<CPUContext>(argument);
}

}  // namespace Algorithm
