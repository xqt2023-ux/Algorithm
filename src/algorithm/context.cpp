#include "context.hpp"

#include "common/library_loader.hpp"
#include "common/util.hpp"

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

  void set(size_t size, int val, void* dst, void* stream) const override {
    std::memset(dst, val, size);
  }

  void read(size_t size, const void* src, void* dst, void* stream) const override {
    std::memcpy(dst, src, size);
  }

  void write(size_t size, const void* src, void* dst, void* stream) const override {
    std::memcpy(dst, src, size);
  }

  void copy(size_t size, const void* src, void* dst, void* stream) const override {
    std::memcpy(dst, src, size);
  }

  void free(void* ptr) const override { fast_free(ptr); }

  std::shared_ptr<IMemoryPool> memory_pool(DataLocation data_location) override {
    return memory_pool_;
  }

 private:
  std::shared_ptr<IMemoryPool> memory_pool_ = nullptr;
};

class CPUContext : public IContext {
 public:
  explicit CPUContext(const Argument& argument) {
    device_id_ = argument.GetSingleArgument<int>("device_id", 0);

    allocator_ = std::make_shared<CPUAllocator>(argument);
  }

  IAllocator* allocator() const override { return allocator_.get(); }

  int device_id() const override { return device_id_; }

  void switch_device() override {}

  void synchronize() override {}

 private:
  int device_id_ = 0;

  std::shared_ptr<IAllocator> allocator_ = nullptr;
};

}  // namespace

REGISTER_CONTEXT(CPU, CPUContext);

std::shared_ptr<IContext> CreateContext(const std::string& context_type, const Argument& argument) {
  if (!ContextRegistry()->Has(context_type)) {
    auto external_library = argument.GetSingleArgument<std::string>("external_library", "");
    if (external_library.empty()) {
      external_library.resize(context_type.size());
      std::transform(context_type.begin(), context_type.end(), external_library.begin(), ::tolower);
      external_library = LibraryLoader::GetRuntimeLibraryPath() + "/" +
                         LibraryLoader::GetSharedName("algorithm_" + external_library);
    }
    static auto library_loader = LibraryLoader();
    CHECK(library_loader.Load(external_library))
        << "Can not load external library: " << external_library;
  }

  auto context = std::shared_ptr<IContext>(ContextRegistry()->Create(context_type, argument));
  CHECK_NOTNULL(context) << "Context: " << context_type
                         << " is not registered, currently registered contexts: "
                         << Util::format_vector(ContextRegistry()->Keys(), ", ", "[", "]");

  return context;
}

ALGORITHM_DEFINE_REGISTRY(ContextRegistry, IContext, const Argument&);

}  // namespace Algorithm
