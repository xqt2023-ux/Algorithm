#include "allocator.hpp"

#include <cstring>

namespace Algorithm {

namespace {

#if defined(__ANDROID__) || defined(ANDROID)
const int MemoryAlignment = 64;
#else
const int MemoryAlignment = 32;
#endif

template <typename T>
T* align_ptr(T* ptr, int n = sizeof(T)) {
  return reinterpret_cast<T*>((reinterpret_cast<size_t>(ptr) + n - 1) & -n);
}

void* fast_malloc(size_t size) {
  void* u_data = new unsigned char[size + sizeof(void*) + MemoryAlignment]();
  unsigned char** a_data = align_ptr(static_cast<unsigned char**>(u_data) + 1, MemoryAlignment);
  a_data[-1] = static_cast<unsigned char*>(u_data);
  return a_data;
}

void fast_free(void* ptr) {
  if (ptr != nullptr) {
    unsigned char* u_data = (static_cast<unsigned char**>(ptr))[-1];
    delete[] u_data;
  }
}

class CPUAllocator : public IAllocator {
 public:
  explicit CPUAllocator(const Argument& argument) {
    memory_pool_ = std::make_shared<MemoryPool>(fast_malloc, fast_free);
  }

  DataLocation data_location() const override { return DataLocation::kHost; }

  void* malloc(size_t size) const override { return fast_malloc(size); }

  void read(size_t size, const void* src, void* dst) const override { std::memcpy(dst, src, size); }

  void write(size_t size, const void* src, void* dst) const override {
    std::memcpy(dst, src, size);
  }

  void copy(size_t size, const void* src, void* dst) const override { std::memcpy(dst, src, size); }

  void free(void* ptr) const override { fast_free(ptr); }

  void set_stream(void* stream) override {}

  std::shared_ptr<IMemoryPool> memory_pool(DataLocation data_location) override {
    return memory_pool_;
  }

 private:
  std::shared_ptr<IMemoryPool> memory_pool_ = nullptr;
};

}  // namespace

template <>
std::shared_ptr<IAllocator> CreateAllocator<DeviceType::kCPU>(const Argument& argument) {
  return std::make_shared<CPUAllocator>(argument);
}

}  // namespace Algorithm
