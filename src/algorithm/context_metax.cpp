#include "context.hpp"

#include "external.hpp"

#include <mxsdk/mx.h>

#define MX_CHECK(func)                                                       \
  do {                                                                       \
    mcError_t err = func;                                                    \
    CHECK_EQ(err, mcSuccess) << #func << " failed: " << mcGetErrorName(err); \
  } while (0)

namespace Algorithm {

namespace {

class MetaXContext : public IContext {
 public:
  explicit MetaXContext(const Argument& argument) {
    device_id_ = argument.GetSingleArgument<int>("device_id", 0);
    use_default_stream_ = argument.GetSingleArgument<bool>("default_cuda_stream", false);

    check_device(device_id_, argument.GetSingleArgument<bool>("debug", false));

    MX_CHECK(mcSetDevice(device_id_));

    if (use_default_stream_) {
      stream_ = mcStreamPerThread;
    } else {
      MX_CHECK(mcStreamCreateWithFlags(&stream_, mcStreamNonBlocking));
    }
    CHECK_NOTNULL(stream_);

    allocator_ = CreateAllocator<DeviceType::kMetaX>(argument);
    allocator_->set_stream(stream_);
  }
  ~MetaXContext() override {
    if (stream_ != nullptr && !use_default_stream_) {
      MX_CHECK(mcStreamDestroy(stream_));
      stream_ = nullptr;
    }
  }

  IAllocator* allocator() const override { return allocator_.get(); }

  DeviceType device_type() const override { return DeviceType::kMetaX; }

  int device_id() const override { return device_id_; }

  void switch_device() override { MX_CHECK(mcSetDevice(device_id_)); }

  void synchronize() override { MX_CHECK(mcStreamSynchronize(stream_)); }

  void* stream() const override {
    CHECK_NOTNULL(stream_);
    return stream_;
  }

 private:
  static void check_device(int device_id, bool debug) {
    auto num_devices = 0u;
    MX_CHECK(mcGetDeviceCount(&num_devices));
    CHECK_GE(device_id, 0);
    CHECK_LT(device_id, num_devices);
    auto prop = mcDeviceProp_t();
    MX_CHECK(mcGetDeviceProperties(&prop, device_id));
    LOG_IF(INFO, debug) << "GPU ID: " << device_id << ", Type: " << prop.Name
                        << ", Capability: " << prop.Major << "." << prop.Minor
                        << ", MP: " << prop.MaxProcessCount;
  }

  int device_id_ = 0;
  bool use_default_stream_ = false;

  std::shared_ptr<IAllocator> allocator_ = nullptr;

  mcStream_t stream_ = mcStream_t();
};  // MetaXContext

}  // namespace

template <>
std::shared_ptr<IContext> CreateContext<DeviceType::kMetaX>(const Argument& argument) {
  return std::make_shared<MetaXContext>(argument);
}

}  // namespace Algorithm
