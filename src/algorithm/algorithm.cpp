#include "algorithm.hpp"
#include "version.hpp"

#include "common/common.hpp"
#include "common/io.hpp"
#include "common/log.hpp"

#include "shadow/shadow.hpp"

#include "tron.pb.h"

#include <fstream>

namespace Algorithm {

void Version(std::string& str, std::string& hash) {
  str = ALGORITHM_VERSION_STRING, hash = ALGORITHM_VERSION_HASH;
}

bool ReadBinaryFile(const std::string& binary_file, std::vector<char>* binary_data) {
  std::ifstream ifs(binary_file, std::ios::binary);
  if (ifs.is_open()) {
    ifs.seekg(0, std::ios::end);
    auto binary_size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    binary_data->resize(binary_size, 0);
    ifs.read(binary_data->data(), binary_size);
    return true;
  }
  return false;
}

template <typename T>
std::vector<char> ParamToBuffer(const T& param) {
#if GOOGLE_PROTOBUF_VERSION >= 3001000
  std::vector<char> buffer(param.ByteSizeLong());
#else
  std::vector<char> buffer(param.ByteSize());
#endif
  CHECK(IO::WriteProtoToArray(param, buffer.data()));
  return buffer;
}

template std::vector<char> ParamToBuffer(const tron::NetParam&);

std::shared_ptr<void> BufferToParam(const std::vector<char>& buffer, const std::string& type) {
  std::shared_ptr<void> param = nullptr;
  if (type == "MetaNetParam") {
    param = std::make_shared<tron::MetaNetParam>();
  } else if (type == "NetParam") {
    param = std::make_shared<tron::NetParam>();
  } else {
    LOG(FATAL) << "Unsupported param type: " << type;
  }
  CHECK(IO::ReadProtoFromArray(buffer.data(), static_cast<int>(buffer.size()),
                               static_cast<google::protobuf::Message*>(param.get())));
  return param;
}

}  // namespace Algorithm

namespace Algorithm {

using ArgumentImpl = struct Argument::Impl : public Shadow::Argument { using Argument::Argument; };

Argument::Argument() : impl_(std::make_shared<ArgumentImpl>()) {}

template <typename T>
Argument::Argument(const T& def) {
  std::vector<std::vector<char>> arguments;
  for (const auto& arg : def.arg()) {
    arguments.push_back(ParamToBuffer(arg));
  }
  impl_ = std::make_shared<ArgumentImpl>(arguments);
}

template Argument::Argument(const tron::MetaNetParam&);
template Argument::Argument(const tron::NetParam&);

template <>
Argument::Argument(const Shadow::Argument& def) {
  impl_ = std::make_shared<ArgumentImpl>(static_cast<const ArgumentImpl&>(def));
}

Argument::Argument(const Argument& argument)
    : impl_(std::make_shared<ArgumentImpl>(*argument.impl_)) {}

Argument& Argument::operator=(const Argument& argument) {
  if (&argument != this) {
    impl_ = std::make_shared<ArgumentImpl>(*argument.impl_);
  }
  return *this;
}

Argument Argument::Merge(const Argument& argument, bool overwrite) {
  return Argument(impl_->Merge(*argument.impl_, overwrite));
}

bool Argument::HasArgument(const std::string& name) const { return impl_->HasArgument(name); }

#define INSTANTIATE_GET_ADD_ARGUMENT(T)                                                         \
  template <>                                                                                   \
  T Argument::GetSingleArgument<T>(const std::string& name, const T& default_value) const {     \
    return impl_->GetSingleArgument<T>(name, default_value);                                    \
  }                                                                                             \
  template <>                                                                                   \
  std::vector<T> Argument::GetRepeatedArgument<T>(const std::string& name,                      \
                                                  const std::vector<T>& default_value) const {  \
    return impl_->GetRepeatedArgument<T>(name, default_value);                                  \
  }                                                                                             \
  template <>                                                                                   \
  void Argument::AddSingleArgument<T>(const std::string& name, const T& value) {                \
    return impl_->AddSingleArgument<T>(name, value);                                            \
  }                                                                                             \
  template <>                                                                                   \
  void Argument::AddRepeatedArgument<T>(const std::string& name, const std::vector<T>& value) { \
    return impl_->AddRepeatedArgument<T>(name, value);                                          \
  }

INSTANTIATE_GET_ADD_ARGUMENT(float);
INSTANTIATE_GET_ADD_ARGUMENT(int);
INSTANTIATE_GET_ADD_ARGUMENT(bool);
INSTANTIATE_GET_ADD_ARGUMENT(std::string);
#undef INSTANTIATE_GET_ADD_ARGUMENT

std::ostream& operator<<(std::ostream& os, const Argument& argument) {
  os << *argument.impl_;
  return os;
}

INSTANTIATE_GET_MEMBER(std::shared_ptr<ArgumentImpl>, Argument, impl_);

const Shadow::Argument& GetArgument(const Argument& argument) {
  return *GetMember(const_cast<Argument&>(argument));
}

}  // namespace Algorithm
