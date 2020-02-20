#include "interface.hpp"

namespace Algorithm {

std::shared_ptr<IMethod> CreateMethod(const std::string &method_module,
                                      const tron::MetaNetParam &meta_net_param,
                                      const Argument &arguments) {
  const auto &method_name = meta_net_param.model_info().method();
  const auto &method_type = method_module + "(" + method_name + ")";
  auto *method = MethodRegistry()->Create(
      method_type, meta_net_param,
      Shadow::ArgumentHelper(arguments.GetArguments()));
  LOG_IF(FATAL, method == nullptr)
      << "Method type: " << method_type
      << " is not registered, currently registered method types: "
      << Util::format_vector(MethodRegistry()->Keys(), ", ", "[", "]");
  return std::shared_ptr<IMethod>(method);
}

ALGORITHM_DEFINE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam &,
                          const Shadow::ArgumentHelper &);

}  // namespace Algorithm
