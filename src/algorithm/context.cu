#include "context.hpp"

#include "external.hpp"

namespace Algorithm {

namespace {

class GPUContext : public IContext {
 public:
  explicit GPUContext(const Argument& argument) {
    device_id_ = argument.GetSingleArgument<int>("device_id", 0);
    default_cuda_stream_ =
        argument.GetSingleArgument<bool>("default_cuda_stream", false);

    check_device(device_id_, argument.GetSingleArgument<bool>("debug", false));

    CUDA_CHECK(cudaSetDevice(device_id_));

    if (default_cuda_stream_) {
      cuda_stream_ = cudaStreamPerThread;
    } else {
      CUDA_CHECK(cudaStreamCreate(&cuda_stream_));
    }

    CHECK_NOTNULL(cuda_stream_);

    allocator_ = CreateAllocator<DeviceType::kGPU>(argument);
    allocator_->set_stream(cuda_stream_);
  }
  ~GPUContext() override {
    if (cuda_stream_ != nullptr && !default_cuda_stream_) {
      CUDA_CHECK(cudaStreamDestroy(cuda_stream_));
      cuda_stream_ = nullptr;
    }
  }

  IAllocator* allocator() const override { return allocator_.get(); }

  DeviceType device_type() const override { return DeviceType::kGPU; }

  int device_id() const override { return device_id_; }

  void switch_device() override { CUDA_CHECK(cudaSetDevice(device_id_)); }

  void synchronize() override {
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_));
  }

  void* stream() const override {
    CHECK_NOTNULL(cuda_stream_);
    return cuda_stream_;
  }

 private:
  static void check_device(int device_id, bool debug) {
    int num_devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    CHECK_GE(device_id, 0);
    CHECK_LT(device_id, num_devices);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    LOG_IF(INFO, debug) << "GPU ID: " << device_id << ", Type: " << prop.name
                        << ", Capability: " << prop.major << "." << prop.minor
                        << ", MP: " << prop.multiProcessorCount
                        << ", Thread/Block: " << prop.maxThreadsPerBlock
                        << ", Thread/MP: " << prop.maxThreadsPerMultiProcessor;
  }

  int device_id_ = 0;
  bool default_cuda_stream_ = false;

  std::shared_ptr<IAllocator> allocator_ = nullptr;

  cudaStream_t cuda_stream_ = nullptr;
};

}  // namespace

template <>
std::shared_ptr<IContext> CreateContext<DeviceType::kGPU>(
    const Argument& argument) {
  return std::make_shared<GPUContext>(argument);
}

}  // namespace Algorithm
