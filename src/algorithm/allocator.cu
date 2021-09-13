#include "allocator.hpp"

#include "external.hpp"

namespace Algorithm {

namespace {

void* malloc_func(size_t size) {
  void* ptr;
  CUDA_CHECK(cudaMalloc(&ptr, size));
  return ptr;
}

void free_func(void* ptr) {
  if (ptr != nullptr) {
    CUDA_CHECK(cudaFree(ptr));
  }
}

void* malloc_host_func(size_t size) {
  void* ptr;
  CUDA_CHECK(cudaMallocHost(&ptr, size));
  return size > 0 ? ptr : nullptr;
}

void free_host_func(void* ptr) {
  if (ptr != nullptr) {
    CUDA_CHECK(cudaFreeHost(ptr));
  }
}

class GPUAllocator : public IAllocator {
 public:
  explicit GPUAllocator(const Argument& argument) {
    device_input_ =
        argument.GetSingleArgument<bool>("device_input", device_input_);
  }

  void* malloc(size_t size) const override {
    void* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, size));
    return ptr;
  }

  void read(size_t size, const void* src, void* dst) const override {
    if (cuda_stream_ == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost,
                                 cuda_stream_));
    }
  }

  void write(size_t size, const void* src, void* dst) const override {
    if (cuda_stream_ == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice,
                                 cuda_stream_));
    }
  }

  void copy(size_t size, const void* src, void* dst) const override {
    if (cuda_stream_ == nullptr) {
      CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice,
                                 cuda_stream_));
    }
  }

  void free(void* ptr) const override { CUDA_CHECK(cudaFree(ptr)); }

  void set_stream(void* stream) override {
    cuda_stream_ = cudaStream_t(stream);
  }

  std::shared_ptr<IMemoryPool> memory_pool() override {
    if (device_input_) {
      static auto memory_pool =
          std::make_shared<MemoryPool<malloc_func, free_func>>();
      return memory_pool;
    } else {
      static auto memory_pool =
          std::make_shared<MemoryPool<malloc_host_func, free_host_func>>();
      return memory_pool;
    }
  }

 private:
  bool device_input_ = false;

  cudaStream_t cuda_stream_ = nullptr;
};

}  // namespace

template <>
std::shared_ptr<IAllocator> CreateAllocator<DeviceType::kGPU>(
    const Argument& argument) {
  return std::make_shared<GPUAllocator>(argument);
}

}  // namespace Algorithm
