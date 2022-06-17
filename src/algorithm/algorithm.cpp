#include "algorithm.hpp"

#include "common/common.hpp"
#include "common/io.hpp"
#include "common/json_helper.hpp"
#include "common/log.hpp"

#include "core/helper.hpp"

#include <fstream>

namespace Algorithm {

bool ReadBinaryFile(const std::string& binary_file,
                    std::vector<char>* binary_data) {
  std::ifstream ifs(binary_file, std::ios::binary);
  if (ifs.is_open()) {
    ifs.seekg(0, std::ios::end);
    auto binary_size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    binary_data->resize(binary_size, 0);
    ifs.read(binary_data->data(), binary_size);
    return true;
  } else {
    return false;
  }
}

}  // namespace Algorithm

namespace Algorithm {

using ArgumentImpl = struct Argument::Impl : public Shadow::ArgumentHelper {
  using ArgumentHelper::ArgumentHelper;

  DEFINE_JSON_SERIALIZATION(arguments_);
};

Argument::Argument() : impl_(std::make_shared<Impl>()) {}

template <typename T>
Argument::Argument(const T& def) : impl_(std::make_shared<Impl>(def)) {}

template Argument::Argument(const tron::NetParam&);
template Argument::Argument(const tron::OpParam&);

Argument::Argument(const void* meta_net_data, int meta_net_data_size) {
  tron::MetaNetParam meta_net_param;
  CHECK(IO::ReadProtoFromArray(meta_net_data, meta_net_data_size,
                               &meta_net_param));
  std::map<std::string, tron::Argument> arguments;
  for (const auto& arg : meta_net_param.arg()) {
    arguments.insert({arg.name(), arg});
  }
  impl_ = std::make_shared<Impl>(arguments);
}

bool Argument::HasArgument(const std::string& name) const {
  return impl_->HasArgument(name);
}

#define INSTANTIATE_GET_ADD_ARGUMENT(T)                                     \
  template <>                                                               \
  T Argument::GetSingleArgument<T>(const std::string& name,                 \
                                   const T& default_value) const {          \
    return impl_->GetSingleArgument<T>(name, default_value);                \
  }                                                                         \
  template <>                                                               \
  std::vector<T> Argument::GetRepeatedArgument<T>(                          \
      const std::string& name, const std::vector<T>& default_value) const { \
    return impl_->GetRepeatedArgument<T>(name, default_value);              \
  }                                                                         \
  template <>                                                               \
  void Argument::AddSingleArgument<T>(const std::string& name,              \
                                      const T& value) {                     \
    return impl_->AddSingleArgument<T>(name, value);                        \
  }                                                                         \
  template <>                                                               \
  void Argument::AddRepeatedArgument<T>(const std::string& name,            \
                                        const std::vector<T>& value) {      \
    return impl_->AddRepeatedArgument<T>(name, value);                      \
  }

INSTANTIATE_GET_ADD_ARGUMENT(float);
INSTANTIATE_GET_ADD_ARGUMENT(int);
INSTANTIATE_GET_ADD_ARGUMENT(bool);
INSTANTIATE_GET_ADD_ARGUMENT(std::string);
#undef INSTANTIATE_GET_ADD_ARGUMENT

std::ostream& operator<<(std::ostream& os, const Argument& argument) {
  os << argument.impl_->json_state();
  return os;
}

INSTANTIATE_GET_MEMBER(std::shared_ptr<ArgumentImpl>, Argument, impl_);

const Shadow::ArgumentHelper& GetArgumentHelper(const Argument& argument) {
  return *GetMember(const_cast<Argument&>(argument));
}

}  // namespace Algorithm
