#include "interface.hpp"

namespace Algorithm {

std::shared_ptr<IPipeLine> CreatePipeLine(const std::string& pipeline_type,
                                          const Argument& arguments) {
  auto pipeline = std::shared_ptr<IPipeLine>(
      PipeLineRegistry()->Create(pipeline_type, arguments));
  CHECK_NOTNULL(pipeline) << "PipeLine: " << pipeline_type
                          << " is not registered, currently registered nodes: "
                          << Util::format_vector(PipeLineRegistry()->Keys(),
                                                 ", ", "[", "]");
  return pipeline;
}

ALGORITHM_DEFINE_REGISTRY(PipeLineRegistry, IPipeLine, const Argument&);

}  // namespace Algorithm

namespace Algorithm {

std::shared_ptr<IMethod> CreateMethod(const std::string& method_module,
                                      const tron::MetaNetParam& meta_net_param,
                                      const Argument& arguments) {
  const auto& method_name = meta_net_param.model_info().method();
  const auto& method_type = method_module + "(" + method_name + ")";
  auto method = std::shared_ptr<IMethod>(MethodRegistry()->Create(
      method_type, meta_net_param,
      Shadow::ArgumentHelper(arguments.GetArguments())));
  CHECK_NOTNULL(method) << "Method: " << method_type
                        << " is not registered, currently registered methods: "
                        << Util::format_vector(MethodRegistry()->Keys(), ", ",
                                               "[", "]");
  return method;
}

ALGORITHM_DEFINE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam&,
                          const Shadow::ArgumentHelper&);

}  // namespace Algorithm
