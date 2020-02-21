#ifndef SRC_ALGORITHM_INTERFACE_HPP
#define SRC_ALGORITHM_INTERFACE_HPP

#include "algorithm.hpp"
#include "pipeline.hpp"

#include "common/common.hpp"
#include "common/helper.hpp"
#include "common/log.hpp"
#include "common/registry.hpp"
#include "common/util.hpp"

#include "core/network.hpp"

namespace Algorithm {

class AutoProfiler {
 public:
  AutoProfiler(std::string name, std::shared_ptr<Profiler> profiler)
      : name_(std::move(name)), profiler_(std::move(profiler)) {
    profiler_->tic(name_);
  }
  ~AutoProfiler() { profiler_->toc(name_); }

 private:
  std::string name_;
  std::shared_ptr<Profiler> profiler_;
};

#define INJECT_PROFILER(Name, Profiler) \
  AutoProfiler ALGORITHM_ANONYMOUS_VARIABLE(l_auto_profiler)(Name, Profiler);

}  // namespace Algorithm

namespace Algorithm {

class IMethod {
 public:
  explicit IMethod(const Shadow::ArgumentHelper &arguments) {
    device_id_ = arguments.GetSingleArgument<int>("device_id", device_id_);
    max_batch_size_ =
        arguments.GetSingleArgument<int>("max_batch_size", max_batch_size_);
  }
  virtual ~IMethod() = default;

  virtual bool SupportExternalPipeLine() const { return false; };

  void SetPipeLine(const std::shared_ptr<IPipeLine> &pipeline) {
    pipeline_ = pipeline;
  }

  void SetProfiler(const std::shared_ptr<Profiler> &profiler) {
    profiler_ = profiler;
  }

 protected:
  int device_id_ = 0, max_batch_size_ = 8;

  std::shared_ptr<IPipeLine> pipeline_ = nullptr;

  std::shared_ptr<Profiler> profiler_ = nullptr;

  DISABLE_COPY_AND_ASSIGN(IMethod);
};

std::shared_ptr<IMethod> CreateMethod(const std::string &method_module,
                                      const tron::MetaNetParam &meta_net_param,
                                      const Argument &arguments);

ALGORITHM_DECLARE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam &,
                           const Shadow::ArgumentHelper &);

#define REGISTER_METHOD(name, ...) \
  ALGORITHM_REGISTER_CLASS(MethodRegistry, name, __VA_ARGS__)

}  // namespace Algorithm

namespace Algorithm {

class IModule {
 public:
  explicit IModule(const Argument &arguments) {
    profiler_ = std::make_shared<Profiler>(
        arguments.GetSingleArgument<bool>("enable_profiler", false));
  }
  virtual ~IModule() = default;

  std::shared_ptr<Profiler> GetProfiler() const { return profiler_; }

 private:
  std::shared_ptr<Profiler> profiler_;

  DISABLE_COPY_AND_ASSIGN(IModule);
};

#define INSTANTIATE_MODULE(M)                                             \
  template <>                                                             \
  ModuleHandle<M>::ModuleHandle(const tron::MetaNetParam &meta_net_param, \
                                const Argument &arguments) {              \
    impl_ = std::make_shared<M>(meta_net_param, arguments);               \
  }                                                                       \
  template <>                                                             \
  template <typename... Args>                                             \
  void ModuleHandle<M>::Run(Args &&... args) {                            \
    INJECT_PROFILER(#M, impl_->GetProfiler());                            \
    impl_->Run(std::forward<Args>(args)...);                              \
  }                                                                       \
  template <>                                                             \
  template <>                                                             \
  void ModuleHandle<M>::Run(std::string &stats_str) {                     \
    stats_str = impl_->GetProfiler()->get_stats_str();                    \
  }

#define DEFINE_MODULE_COMMON_FIELD(Type)                                   \
  Type##Module(const tron::MetaNetParam &meta_net_param,                   \
               const Argument &arguments)                                  \
      : IModule(arguments) {                                               \
    method_ = std::dynamic_pointer_cast<I##Type##Method>(CreateMethod(     \
        I##Type##Method::GetModuleName(), meta_net_param, arguments));     \
    method_->SetProfiler(GetProfiler());                                   \
  }                                                                        \
  void SetPipeLine(const std::shared_ptr<IPipeLine> &pipeline) {           \
    CHECK(method_->SupportExternalPipeLine())                              \
        << "External pipeline is not supported";                           \
    method_->SetPipeLine(pipeline);                                        \
    LOG(INFO) << "Finished setup external pipeline: " << pipeline->Name(); \
  }

#define DECLARE_MODULE_RUN_FUNCTION(...) void Run(__VA_ARGS__)

#define DEFINE_MODULE_RUN_FUNCTION(M, ...)         \
  template void ModuleHandle<M>::Run(__VA_ARGS__); \
  void M::Run(__VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_INTERFACE_HPP
