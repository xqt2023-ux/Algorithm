#include "common.hpp"

#include <algorithm/interface.hpp>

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

  void set(size_t size, int val, void* dst, void* arg_stream) const {
    auto stream = static_cast<mcStream_t>(arg_stream);
    if (stream == nullptr) {
      MX_CHECK(mcMemset(dst, val, size));
    } else {
      MX_CHECK(mcMemsetAsync(dst, val, size, stream));
    }
  }

  void read(size_t size, const void* src, void* dst, void* arg_stream) const override {
    auto stream = static_cast<mcStream_t>(arg_stream);
    if (stream == nullptr) {
      MX_CHECK(mcMemcpy(dst, src, size, mcMemcpyDeviceToHost));
    } else {
      MX_CHECK(mcMemcpyAsync(dst, src, size, mcMemcpyDeviceToHost, stream));
    }
  }

  void write(size_t size, const void* src, void* dst, void* arg_stream) const override {
    auto stream = static_cast<mcStream_t>(arg_stream);
    if (stream == nullptr) {
      MX_CHECK(mcMemcpy(dst, src, size, mcMemcpyHostToDevice));
    } else {
      MX_CHECK(mcMemcpyAsync(dst, src, size, mcMemcpyHostToDevice, stream));
    }
  }

  void copy(size_t size, const void* src, void* dst, void* arg_stream) const override {
    auto stream = static_cast<mcStream_t>(arg_stream);
    if (stream == nullptr) {
      MX_CHECK(mcMemcpy(dst, src, size, mcMemcpyDeviceToDevice));
    } else {
      MX_CHECK(mcMemcpyAsync(dst, src, size, mcMemcpyDeviceToDevice, stream));
    }
  }

  void free(void* ptr) const override { mx_free(ptr); }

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

    allocator_ = std::make_shared<MetaXAllocator>(argument);
  }
  ~MetaXContext() override {
    if (stream_ != nullptr && !use_default_stream_) {
      MX_CHECK(mcStreamDestroy(stream_));
      stream_ = nullptr;
    }
  }

  IAllocator* allocator() const override { return allocator_.get(); }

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

REGISTER_CONTEXT(MetaX, MetaXContext);

}  // namespace

auto metax_create_memory_pool() -> std::unique_ptr<MemoryPool> {
  return std::make_unique<MemoryPool>(mx_malloc, mx_free);
}

}  // namespace Algorithm
