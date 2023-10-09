#include "allocator.hpp"

#include "context.hpp"

#include <cstring>

#include <mxsdk/mx.h>

#define MX_CHECK(func)                                                       \
  do {                                                                       \
    mcError_t err = func;                                                    \
    CHECK_EQ(err, mcSuccess) << #func << " failed: " << mcGetErrorName(err); \
  } while (0)

namespace Algorithm {
namespace {

void* mx_malloc(size_t size) {
  void* ptr = nullptr;
  if (size > 0) {
    MX_CHECK(mcMalloc(&ptr, size));
  }
  return ptr;
}

void mx_free(void* ptr) {
  if (ptr != nullptr) {
    MX_CHECK(mcFree(ptr));
  }
}

void* mx_malloc_host(size_t size) {
  void* ptr = nullptr;
  if (size > 0) {
    MX_CHECK(mcMallocHost(&ptr, size, mcMallocHostDefault));
  }
  return ptr;
}

void mx_free_host(void* ptr) {
  if (ptr != nullptr) {
    MX_CHECK(mcFreeHost(ptr));
  }
}

class MetaXAllocator : public IAllocator {
 public:
  explicit MetaXAllocator(const Argument& argument) {
    device_memory_pool_ = std::make_shared<MemoryPool>(mx_malloc, mx_free);
    host_memory_pool_ = std::make_shared<MemoryPool>(mx_malloc_host, mx_free_host);
  }

  DataLocation data_location() const override { return DataLocation::kDevice; }

  void* malloc(size_t size) const override { return mx_malloc(size); }

  void read(size_t size, const void* src, void* dst) const override {
    if (stream_ == nullptr) {
      MX_CHECK(mcMemcpy(dst, src, size, mcMemcpyDeviceToHost));
    } else {
      MX_CHECK(mcMemcpyAsync(dst, src, size, mcMemcpyDeviceToHost, stream_));
    }
  }

  void write(size_t size, const void* src, void* dst) const override {
    if (stream_ == nullptr) {
      MX_CHECK(mcMemcpy(dst, src, size, mcMemcpyHostToDevice));
    } else {
      MX_CHECK(mcMemcpyAsync(dst, src, size, mcMemcpyHostToDevice, stream_));
    }
  }

  void copy(size_t size, const void* src, void* dst) const override {
    if (stream_ == nullptr) {
      MX_CHECK(mcMemcpy(dst, src, size, mcMemcpyDeviceToDevice));
    } else {
      MX_CHECK(mcMemcpyAsync(dst, src, size, mcMemcpyDeviceToDevice, stream_));
    }
  }

  void free(void* ptr) const override { mx_free(ptr); }

  void set_stream(void* stream) override { stream_ = static_cast<mcStream_t>(stream); }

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

  mcStream_t stream_ = nullptr;
};

}  // namespace

template <>
std::shared_ptr<IAllocator> CreateAllocator<DeviceType::kMetaX>(const Argument& argument) {
  return std::make_shared<MetaXAllocator>(argument);
}

}  // namespace Algorithm
