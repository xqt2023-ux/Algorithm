#include "common.hpp"

namespace Algorithm {

namespace {

class AscendCLInitProtector {
 public:
  explicit AscendCLInitProtector(const std::string& config_path) {
    auto err = aclInit(config_path.empty() ? nullptr : config_path.c_str());
    CHECK(err == ACL_SUCCESS || err == ACL_ERROR_REPEAT_INITIALIZE) << "err is " << err;
    is_init_ = err == ACL_SUCCESS;
  }
  ~AscendCLInitProtector() {
    if (is_init_) {
      auto err = aclFinalize();
      CHECK(err == ACL_SUCCESS || err == ACL_ERROR_REPEAT_FINALIZE) << "err is " << err;
    }
  }

 private:
  bool is_init_ = false;
};

void* aclrt_malloc_func(size_t size) {
  void* ptr = nullptr;
  if (size > 0) {
    CANN_CHECK(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
  }
  return ptr;
}

void aclrt_free_func(void* ptr) {
  if (ptr != nullptr) {
    CANN_CHECK(aclrtFree(ptr));
  }
}

void* aclrt_malloc_host_func(size_t size) {
  void* ptr = nullptr;
  if (size > 0) {
    CANN_CHECK(aclrtMallocHost(&ptr, size));
  }
  return ptr;
}

void aclrt_free_host_func(void* ptr) {
  if (ptr != nullptr) {
    CANN_CHECK(aclrtFreeHost(ptr));
  }
}

class AscendCLAllocator : public IAllocator {
 public:
  explicit AscendCLAllocator(const Argument& argument) {
    CANN_CHECK(aclrtGetRunMode(&run_mode_));
    device_memory_pool_ = std::make_shared<MemoryPool>(aclrt_malloc_func, aclrt_free_func);
    host_memory_pool_ = std::make_shared<MemoryPool>(aclrt_malloc_host_func, aclrt_free_host_func);
  }

  DataLocation data_location() const override {
    return run_mode_ == ACL_DEVICE ? DataLocation::kHost : DataLocation::kDevice;
  }

  void* malloc(size_t size) const override {
    void* ptr = nullptr;
    if (size > 0) {
      CANN_CHECK(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
    }
    return ptr;
  }

  void set(size_t size, int val, void* dst, void* stream) const override {
    if (run_mode_ == ACL_DEVICE) {
      std::memset(dst, val, size);
    } else {
      if (stream == nullptr) {
        CANN_CHECK(aclrtMemset(dst, size, val, size));
      } else {
        CANN_CHECK(aclrtMemsetAsync(dst, size, val, size, static_cast<aclrtStream>(stream)));
      }
    }
  }

  void read(size_t size, const void* src, void* dst, void* stream) const override {
    if (run_mode_ == ACL_DEVICE) {
      std::memcpy(dst, src, size);
    } else {
      if (stream == nullptr) {
        CANN_CHECK(aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_HOST));
      } else {
        CANN_CHECK(aclrtMemcpyAsync(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_HOST,
                                    static_cast<aclrtStream>(stream)));
      }
    }
  }

  void write(size_t size, const void* src, void* dst, void* stream) const override {
    if (run_mode_ == ACL_DEVICE) {
      std::memcpy(dst, src, size);
    } else {
      if (stream == nullptr) {
        CANN_CHECK(aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_HOST_TO_DEVICE));
      } else {
        CANN_CHECK(aclrtMemcpyAsync(dst, size, src, size, ACL_MEMCPY_HOST_TO_DEVICE,
                                    static_cast<aclrtStream>(stream)));
      }
    }
  }

  void copy(size_t size, const void* src, void* dst, void* stream) const override {
    if (run_mode_ == ACL_DEVICE) {
      std::memcpy(dst, src, size);
    } else {
      if (stream == nullptr) {
        CANN_CHECK(aclrtMemcpy(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_DEVICE));
      } else {
        CANN_CHECK(aclrtMemcpyAsync(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                    static_cast<aclrtStream>(stream)));
      }
    }
  }

  void free(void* ptr) const override {
    if (ptr != nullptr) {
      CANN_CHECK(aclrtFree(ptr));
    }
  }

  std::shared_ptr<IMemoryPool> memory_pool(DataLocation data_location) override {
    if (run_mode_ == ACL_DEVICE) {
      return device_memory_pool_;
    } else {
      switch (data_location) {
        case DataLocation::kDevice:
          return device_memory_pool_;
        case DataLocation::kHost:
          return host_memory_pool_;
        default:
          return nullptr;
      }
    }
  }

 private:
  std::shared_ptr<IMemoryPool> device_memory_pool_ = nullptr;
  std::shared_ptr<IMemoryPool> host_memory_pool_ = nullptr;

  aclrtRunMode run_mode_ = ACL_DEVICE;
};

class AscendCLContext : public IContext {
 public:
  explicit AscendCLContext(const Argument& argument) {
    static AscendCLInitProtector g_protector(
        argument.GetSingleArgument<std::string>("config_path", ""));

    device_id_ = argument.GetSingleArgument<int>("device_id", 0);
    use_cann_mpi_ = argument.GetSingleArgument<bool>("use_cann_mpi", false);

    static auto device_info = check_device(device_id_);
    LOG_IF(INFO, argument.GetSingleArgument<bool>("debug", false)) << device_info;

    CANN_CHECK(aclrtCreateContext(&acl_context_, device_id_));
    CANN_CHECK(aclrtCreateStream(&acl_stream_));
    if (use_cann_mpi_) {
      CANN_CHECK(hi_mpi_sys_init());
    }

    allocator_ = std::make_shared<AscendCLAllocator>(argument);
  }
  ~AscendCLContext() override {
    CANN_CHECK(aclrtSetCurrentContext(acl_context_));
    CANN_CHECK(aclrtSynchronizeStream(acl_stream_));
    if (use_cann_mpi_) {
      CANN_CHECK(hi_mpi_sys_exit());
    }
    CANN_CHECK(aclrtDestroyStream(acl_stream_));
    allocator_.reset();
    CANN_CHECK(aclrtDestroyContext(acl_context_));
  }

  IAllocator* allocator() const override {
    CANN_CHECK(aclrtSetCurrentContext(acl_context_));
    return allocator_.get();
  }

  int device_id() const override { return device_id_; }

  void switch_device() override { CANN_CHECK(aclrtSetCurrentContext(acl_context_)); }

  void synchronize() override { CANN_CHECK(aclrtSynchronizeStream(acl_stream_)); }

  void* stream() const override {
    CHECK_NOTNULL(acl_stream_);
    return acl_stream_;
  }

 private:
  static std::string check_device(int device_id) {
    std::uint32_t num_devices = 0;
    CANN_CHECK(aclrtGetDeviceCount(&num_devices));
    CHECK_GE(device_id, 0);
    CHECK_LT(device_id, num_devices);
    std::int32_t major, minor, patch;
    CANN_CHECK(aclrtGetVersion(&major, &minor, &patch));
    aclrtRunMode run_mode;
    CANN_CHECK(aclrtGetRunMode(&run_mode));
    std::stringstream ss;
    ss << "Device ID: " << device_id << ", Version: " << major << "." << minor << "." << patch
       << ", Run Mode: " << (run_mode == ACL_HOST ? "Host" : "Device");
    return ss.str();
  }

  int device_id_ = 0;
  bool use_cann_mpi_ = false;

  std::shared_ptr<IAllocator> allocator_ = nullptr;

  aclrtContext acl_context_ = nullptr;
  aclrtStream acl_stream_ = nullptr;
};

}  // namespace

REGISTER_CONTEXT(CANN, AscendCLContext);

}  // namespace Algorithm
