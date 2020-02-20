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

 protected:
  int device_id_ = 0, max_batch_size_ = 8;

  std::shared_ptr<IPipeLine> pipeline_ = nullptr;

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

#define INSTANTIATE_MODULE(M)                                             \
  template <>                                                             \
  ModuleHandle<M>::ModuleHandle(const tron::MetaNetParam &meta_net_param, \
                                const Argument &arguments) {              \
    impl_ = std::make_shared<M>(meta_net_param, arguments);               \
  }                                                                       \
  template <>                                                             \
  template <typename... Args>                                             \
  void ModuleHandle<M>::Run(Args &&... args) {                            \
    impl_->Run(std::forward<Args>(args)...);                              \
  }

#define DEFINE_MODULE_COMMON_FIELD(Type)                                   \
  Type##Module(const tron::MetaNetParam &meta_net_param,                   \
               const Argument &arguments) {                                \
    method_ = std::dynamic_pointer_cast<I##Type##Method>(CreateMethod(     \
        I##Type##Method::GetModuleName(), meta_net_param, arguments));     \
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
