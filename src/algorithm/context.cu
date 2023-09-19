#include "context.hpp"

#include "external.hpp"

namespace Algorithm {

namespace {

void* cuda_malloc_func(size_t size) {
  void* ptr = nullptr;
  if (size > 0) {
    CUDA_CHECK(cudaMalloc(&ptr, size));
  }
  return ptr;
}

void cuda_free_func(void* ptr) {
  if (ptr != nullptr) {
    CUDA_CHECK(cudaFree(ptr));
  }
}

void* cuda_malloc_host_func(size_t size) {
  void* ptr = nullptr;
  if (size > 0) {
    CUDA_CHECK(cudaMallocHost(&ptr, size));
  }
  return ptr;
}

void cuda_free_host_func(void* ptr) {
  if (ptr != nullptr) {
    CUDA_CHECK(cudaFreeHost(ptr));
  }
}

class CUDAAllocator : public IAllocator {
 public:
  explicit CUDAAllocator(const Argument& argument) {
    device_memory_pool_ = std::make_shared<MemoryPool>(cuda_malloc_func, cuda_free_func);
    host_memory_pool_ = std::make_shared<MemoryPool>(cuda_malloc_host_func, cuda_free_host_func);
  }

  DataLocation data_location() const override { return DataLocation::kDevice; }

  void* malloc(size_t size) const override {
    void* ptr = nullptr;
    if (size > 0) {
      CUDA_CHECK(cudaMalloc(&ptr, size));
    }
    return ptr;
  }

  void set(size_t size, int val, void* dst, void* stream) const override {
    if (stream == nullptr) {
      CUDA_CHECK(cudaMemset(dst, val, size));
    } else {
      CUDA_CHECK(cudaMemsetAsync(dst, val, size, static_cast<cudaStream_t>(stream)));
    }
  }

  void read(size_t size, const void* src, void* dst, void* stream) const override {
    if (stream == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost,
                                 static_cast<cudaStream_t>(stream)));
    }
  }

  void write(size_t size, const void* src, void* dst, void* stream) const override {
    if (stream == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice,
                                 static_cast<cudaStream_t>(stream)));
    }
  }

  void copy(size_t size, const void* src, void* dst, void* stream) const override {
    if (stream == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice,
                                 static_cast<cudaStream_t>(stream)));
    }
  }

  void free(void* ptr) const override {
    if (ptr != nullptr) {
      CUDA_CHECK(cudaFree(ptr));
    }
  }

  std::shared_ptr<IMemoryPool> memory_pool(DataLocation data_location) override {
    switch (data_location) {
      case DataLocation::kDevice:
        return device_memory_pool_;
      case DataLocation::kHost:
        return host_memory_pool_;
      default:
        return nullptr;
    }
  }

 private:
  std::shared_ptr<IMemoryPool> device_memory_pool_ = nullptr;
  std::shared_ptr<IMemoryPool> host_memory_pool_ = nullptr;
};

class CUDAContext : public IContext {
 public:
  explicit CUDAContext(const Argument& argument) {
    device_id_ = argument.GetSingleArgument<int>("device_id", 0);
    default_cuda_stream_ = argument.GetSingleArgument<bool>("default_cuda_stream", false);

    static auto device_info = check_device(device_id_);
    LOG_IF(INFO, argument.GetSingleArgument<bool>("debug", false)) << device_info;

    CUDA_CHECK(cudaSetDevice(device_id_));

    if (default_cuda_stream_) {
      cuda_stream_ = cudaStreamPerThread;
    } else {
      CUDA_CHECK(cudaStreamCreate(&cuda_stream_));
    }

    CHECK_NOTNULL(cuda_stream_);

    allocator_ = std::make_shared<CUDAAllocator>(argument);
  }
  ~CUDAContext() override {
    if (cuda_stream_ != nullptr && !default_cuda_stream_) {
      CUDA_CHECK(cudaStreamDestroy(cuda_stream_));
      cuda_stream_ = nullptr;
    }
  }

  IAllocator* allocator() const override { return allocator_.get(); }

  int device_id() const override { return device_id_; }

  void switch_device() override { CUDA_CHECK(cudaSetDevice(device_id_)); }

  void synchronize() override { CUDA_CHECK(cudaStreamSynchronize(cuda_stream_)); }

  void* stream() const override {
    CHECK_NOTNULL(cuda_stream_);
    return cuda_stream_;
  }

 private:
  static std::string check_device(int device_id) {
    int num_devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    CHECK_GE(device_id, 0);
    CHECK_LT(device_id, num_devices);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::stringstream ss;
    ss << "Device ID: " << device_id << ", Type: " << prop.name << ", Capability: " << prop.major
       << "." << prop.minor << ", MP: " << prop.multiProcessorCount
       << ", Thread/Block: " << prop.maxThreadsPerBlock
       << ", Thread/MP: " << prop.maxThreadsPerMultiProcessor;
    return ss.str();
  }

  int device_id_ = 0;
  bool default_cuda_stream_ = false;

  std::shared_ptr<IAllocator> allocator_ = nullptr;

  cudaStream_t cuda_stream_ = nullptr;
};

}  // namespace

REGISTER_CONTEXT(CUDA, CUDAContext);

}  // namespace Algorithm
