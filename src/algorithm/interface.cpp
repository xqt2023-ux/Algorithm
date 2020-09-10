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

extern const Shadow::ArgumentHelper& GetArgumentHelper(
    const std::shared_ptr<Argument::Impl>& impl);

std::shared_ptr<IMethod> CreateMethod(const std::string& module_name,
                                      const tron::MetaNetParam& meta_net_param,
                                      const Argument& arguments) {
  tron::MetaNetParam _meta_net_param;
  if (arguments.HasArgument("net_id")) {
    int net_id = arguments.GetSingleArgument<int>("net_id", 0);
    CHECK_GE(net_id, 0);
    CHECK_LT(net_id, meta_net_param.network_size());
    const auto& method = arguments.GetSingleArgument<std::string>("method", "");
    CHECK(!method.empty());
    _meta_net_param.add_network()->CopyFrom(meta_net_param.network(net_id));
    _meta_net_param.mutable_model_info()->set_method(method);
  } else {
    _meta_net_param = meta_net_param;
  }
  const auto& method_name = _meta_net_param.model_info().method();
  const auto& method_type = module_name + "(" + method_name + ")";
  auto method = std::shared_ptr<IMethod>(MethodRegistry()->Create(
      method_type, _meta_net_param, GetArgumentHelper(arguments.impl_)));
  CHECK_NOTNULL(method) << "Method: " << method_type
                        << " is not registered, currently registered methods: "
                        << Util::format_vector(MethodRegistry()->Keys(), ", ",
                                               "[", "]");
  method->GetNetworkArgument() = Argument(_meta_net_param.network(0));
  return method;
}

ALGORITHM_DEFINE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam&,
                          const Shadow::ArgumentHelper&);

}  // namespace Algorithm
