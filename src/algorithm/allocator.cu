#include "allocator.hpp"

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

  void read(size_t size, const void* src, void* dst) const override {
    if (cuda_stream_ == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, cuda_stream_));
    }
  }

  void write(size_t size, const void* src, void* dst) const override {
    if (cuda_stream_ == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, cuda_stream_));
    }
  }

  void copy(size_t size, const void* src, void* dst) const override {
    if (cuda_stream_ == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice, cuda_stream_));
    }
  }

  void free(void* ptr) const override {
    if (ptr != nullptr) {
      CUDA_CHECK(cudaFree(ptr));
    }
  }

  void set_stream(void* stream) override { cuda_stream_ = static_cast<cudaStream_t>(stream); }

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

  cudaStream_t cuda_stream_ = nullptr;
};

}  // namespace

template <>
std::shared_ptr<IAllocator> CreateAllocator<DeviceType::kCUDA>(const Argument& argument) {
  return std::make_shared<CUDAAllocator>(argument);
}

}  // namespace Algorithm
