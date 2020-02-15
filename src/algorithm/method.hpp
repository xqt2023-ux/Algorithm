#ifndef SRC_ALGORITHM_METHOD_HPP
#define SRC_ALGORITHM_METHOD_HPP

#include "algorithm.hpp"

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

 protected:
  int device_id_ = 0, max_batch_size_ = 8;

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

#endif  // SRC_ALGORITHM_METHOD_HPP
