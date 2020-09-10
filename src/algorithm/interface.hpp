#ifndef SRC_ALGORITHM_INTERFACE_HPP_
#define SRC_ALGORITHM_INTERFACE_HPP_

#include "algorithm.hpp"
#include "worker.hpp"

#include "common/allocator.hpp"
#include "common/common.hpp"
#include "common/helper.hpp"
#include "common/io.hpp"
#include "common/log.hpp"
#include "common/registry.hpp"
#include "common/util.hpp"

#include "core/network.hpp"

namespace Algorithm {

class AutoProfiler {
 public:
  AutoProfiler(std::string name, std::shared_ptr<Profiler> profiler)
      : name_(std::move(name)), profiler_(std::move(profiler)) {
    if (profiler_ != nullptr) {
      profiler_->tic(name_);
    }
  }
  ~AutoProfiler() {
    if (profiler_ != nullptr) {
      profiler_->toc(name_);
    }
  }

 private:
  std::string name_;
  std::shared_ptr<Profiler> profiler_;
};

#define INJECT_PROFILER(Name, Profiler) \
  AutoProfiler ALGORITHM_ANONYMOUS_VARIABLE(l_auto_profiler)(Name, Profiler);

}  // namespace Algorithm

namespace Algorithm {

std::shared_ptr<IPipeLine> CreatePipeLine(const std::string& pipeline_type,
                                          const Argument& arguments = {});

ALGORITHM_DECLARE_REGISTRY(PipeLineRegistry, IPipeLine, const Argument&);

#define REGISTER_PIPELINE(name, ...) \
  ALGORITHM_REGISTER_CLASS(PipeLineRegistry, name, __VA_ARGS__)

}  // namespace Algorithm

namespace Algorithm {

class IMethod {
 public:
  explicit IMethod(const Shadow::ArgumentHelper& arguments) {
    max_batch_size_ =
        arguments.GetSingleArgument<int>("max_batch_size", max_batch_size_);
    worker_ = std::make_shared<Worker>(
        arguments.GetSingleArgument<int>("max_pipeline_thread", 1));
#if defined(USE_CUDA)
    allocator_ = GetAllocator<DeviceType::kGPU>();
    allocator_->set_stream(cudaStreamPerThread);
#else
    allocator_ = GetAllocator<DeviceType::kCPU>();
#endif
  }
  virtual ~IMethod() = default;

  virtual bool SupportExternalPipeLine() const { return true; };

  void SetPipeLine(const std::shared_ptr<IPipeLine>& pipeline) {
    if (!pipeline->CanRunAsync()) {
      worker_ = std::make_shared<Worker>(0);
    }
    pipeline_ = pipeline;
  }

  void SetProfiler(const std::shared_ptr<Profiler>& profiler) {
    profiler_ = profiler;
  }

  Argument& GetNetworkArgument() { return network_argument_; }

  virtual std::vector<VecInt> GetNetworkInputShapes() const = 0;

 protected:
  static void RunConvert(const std::vector<const void*> inputs,
                         std::vector<void*> outputs) {
    static auto convert_ = CreatePipeLine("ConvertPipeLine");
    convert_->Run(inputs, outputs);
  }

  int max_batch_size_ = 8;

  Argument network_argument_;

  std::shared_ptr<Worker> worker_ = nullptr;
  std::shared_ptr<IPipeLine> pipeline_ = nullptr;
  std::shared_ptr<Profiler> profiler_ = nullptr;
  std::shared_ptr<Allocator> allocator_ = nullptr;

  DISABLE_COPY_AND_ASSIGN(IMethod);
};

std::shared_ptr<IMethod> CreateMethod(const std::string& module_name,
                                      const tron::MetaNetParam& meta_net_param,
                                      const Argument& arguments);

ALGORITHM_DECLARE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam&,
                           const Shadow::ArgumentHelper&);

#define REGISTER_METHOD(name, ...) \
  ALGORITHM_REGISTER_CLASS(MethodRegistry, name, __VA_ARGS__)

}  // namespace Algorithm

namespace Algorithm {

class IModule {
 public:
  explicit IModule(const Argument& arguments) {
    profiler_ = std::make_shared<Profiler>(
        arguments.GetSingleArgument<bool>("enable_profiler", false));
  }
  virtual ~IModule() = default;

  std::shared_ptr<Profiler> GetProfiler() const { return profiler_; }

 private:
  std::shared_ptr<Profiler> profiler_ = nullptr;

  DISABLE_COPY_AND_ASSIGN(IModule);
};

#define INSTANTIATE_MODULE(M)                                              \
  template <>                                                              \
  ModuleHandle<M>::ModuleHandle(const tron::MetaNetParam& meta_net_param,  \
                                const Argument& arguments) {               \
    impl_ = std::make_shared<M>(meta_net_param, arguments);                \
  }                                                                        \
  template <>                                                              \
  ModuleHandle<M>::ModuleHandle(const void* meta_net_data,                 \
                                int meta_net_data_size,                    \
                                const Argument& arguments) {               \
    tron::MetaNetParam meta_net_param;                                     \
    CHECK(IO::ReadProtoFromArray(meta_net_data, meta_net_data_size,        \
                                 &meta_net_param));                        \
    impl_ = std::make_shared<M>(meta_net_param, arguments);                \
  }                                                                        \
  template <>                                                              \
  template <typename... Args>                                              \
  void ModuleHandle<M>::Run(Args&&... args) {                              \
    INJECT_PROFILER(#M, impl_->GetProfiler());                             \
    impl_->Run(std::forward<Args>(args)...);                               \
  }                                                                        \
  template <>                                                              \
  template <>                                                              \
  void ModuleHandle<M>::Run(const std::string& name,                       \
                            const std::shared_ptr<IPipeLine>& pipeline) {  \
    CHECK_EQ(name, "SetPipeLine");                                         \
    impl_->SetPipeLine(pipeline);                                          \
  }                                                                        \
  template <>                                                              \
  template <>                                                              \
  void ModuleHandle<M>::Run(const std::string& name,                       \
                            Argument& network_argument) {                  \
    CHECK_EQ(name, "GetNetworkArgument");                                  \
    network_argument = impl_->GetNetworkArgument();                        \
  }                                                                        \
  template <>                                                              \
  template <>                                                              \
  void ModuleHandle<M>::Run(const std::string& name,                       \
                            std::vector<VecInt>& network_input_shapes) {   \
    CHECK_EQ(name, "GetNetworkInputShapes");                               \
    network_input_shapes = impl_->GetNetworkInputShapes();                 \
  }                                                                        \
  template <>                                                              \
  template <>                                                              \
  void ModuleHandle<M>::Run(const std::string& name, std::string& stats) { \
    CHECK_EQ(name, "GetStats");                                            \
    stats = impl_->GetProfiler()->get_stats_str();                         \
  }

#define DEFINE_MODULE_COMMON_FIELD(Type)                         \
  Type##Module(const tron::MetaNetParam& meta_net_param,         \
               const Argument& arguments)                        \
      : IModule(arguments) {                                     \
    method_ = std::dynamic_pointer_cast<I##Type##Method>(        \
        CreateMethod(#Type, meta_net_param, arguments));         \
    CHECK_NOTNULL(method_);                                      \
    method_->SetProfiler(GetProfiler());                         \
  }                                                              \
  void SetPipeLine(const std::shared_ptr<IPipeLine>& pipeline) { \
    CHECK(method_->SupportExternalPipeLine())                    \
        << "External pipeline is not supported";                 \
    method_->SetPipeLine(pipeline);                              \
  }                                                              \
  Argument GetNetworkArgument() const {                          \
    return method_->GetNetworkArgument();                        \
  }                                                              \
  std::vector<VecInt> GetNetworkInputShapes() const {            \
    return method_->GetNetworkInputShapes();                     \
  }

#define DECLARE_MODULE_RUN_FUNCTION(...) void Run(__VA_ARGS__)

#define DEFINE_MODULE_RUN_FUNCTION(M, ...)         \
  template void ModuleHandle<M>::Run(__VA_ARGS__); \
  void M::Run(__VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_INTERFACE_HPP_
