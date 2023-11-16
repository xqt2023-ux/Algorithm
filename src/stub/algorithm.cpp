#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

#include <functional>
#include <map>

#define ALGORITHM_STUB_IMPL                              \
  do {                                                   \
    LOG(WARNING) << "You are linking with stub library"; \
  } while (0)

namespace tron {

class MetaNetParam;
class NetParam;

}  // namespace tron

namespace Shadow {

class Argument;

}  // namespace Shadow

namespace cv {

class Mat;

}  // namespace cv

class sm_image;

namespace Algorithm {

void Version(std::string&, std::string&) { ALGORITHM_STUB_IMPL; }

bool ReadBinaryFile(const std::string&, std::vector<char>*) {
  ALGORITHM_STUB_IMPL;
  return false;
}

template <typename T>
std::vector<char> ParamToBuffer(const T&) {
  ALGORITHM_STUB_IMPL;
  return {};
}

template std::vector<char> ParamToBuffer(const tron::NetParam&);

std::shared_ptr<void> BufferToParam(const std::vector<char>& buffer, const std::string& type) {
  ALGORITHM_STUB_IMPL;
  return nullptr;
}

}  // namespace Algorithm

namespace Algorithm {

Argument::Argument() { ALGORITHM_STUB_IMPL; }

template <typename T>
Argument::Argument(const T&) {
  ALGORITHM_STUB_IMPL;
}

template Argument::Argument(const tron::MetaNetParam&);
template Argument::Argument(const tron::NetParam&);
template Argument::Argument(const Shadow::Argument&);

Argument::Argument(const Argument&) { ALGORITHM_STUB_IMPL; }

Argument& Argument::operator=(const Argument& argument) {
  if (&argument != this) {
    ALGORITHM_STUB_IMPL;
  }
  return *this;
}

Argument Argument::Merge(const Argument&, bool) {
  ALGORITHM_STUB_IMPL;
  return {};
}

bool Argument::HasArgument(const std::string&) const {
  ALGORITHM_STUB_IMPL;
  return false;
}

#define INSTANTIATE_GET_ADD_ARGUMENT(T)                                                      \
  template <>                                                                                \
  T Argument::GetSingleArgument<T>(const std::string&, const T&) const {                     \
    ALGORITHM_STUB_IMPL;                                                                     \
    return T{};                                                                              \
  }                                                                                          \
  template <>                                                                                \
  std::vector<T> Argument::GetRepeatedArgument<T>(const std::string&, const std::vector<T>&) \
      const {                                                                                \
    ALGORITHM_STUB_IMPL;                                                                     \
    return {};                                                                               \
  }                                                                                          \
  template <>                                                                                \
  void Argument::AddSingleArgument<T>(const std::string&, const T&) {                        \
    ALGORITHM_STUB_IMPL;                                                                     \
  }                                                                                          \
  template <>                                                                                \
  void Argument::AddRepeatedArgument<T>(const std::string&, const std::vector<T>&) {         \
    ALGORITHM_STUB_IMPL;                                                                     \
  }

INSTANTIATE_GET_ADD_ARGUMENT(float);
INSTANTIATE_GET_ADD_ARGUMENT(int);
INSTANTIATE_GET_ADD_ARGUMENT(bool);
INSTANTIATE_GET_ADD_ARGUMENT(std::string);

std::ostream& operator<<(std::ostream& os, const Argument&) {
  ALGORITHM_STUB_IMPL;
  return os;
}

}  // namespace Algorithm

namespace Algorithm {

#define INSTANTIATE_MODULE(M)                                                        \
  template <>                                                                        \
  ModuleHandle<M>::ModuleHandle(const void*, int, const Argument&) {                 \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&,                                      \
                            const std::function<std::shared_ptr<IPipeLine>()>&) {    \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&, const std::shared_ptr<IPipeLine>&) { \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&, const std::shared_ptr<IProfiler>&) { \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&, Argument&) {                         \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&, VecString&) {                        \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&, std::vector<VecInt>&) {              \
    ALGORITHM_STUB_IMPL;                                                             \
  }                                                                                  \
  template <>                                                                        \
  template <>                                                                        \
  void ModuleHandle<M>::Run(const std::string&, std::string&) {                      \
    ALGORITHM_STUB_IMPL;                                                             \
  }

#define INSTANTIATE_MODULE_RUN(M, ...)     \
  template <>                              \
  template <>                              \
  void ModuleHandle<M>::Run(__VA_ARGS__) { \
    ALGORITHM_STUB_IMPL;                   \
  }

#define INSTANTIATE_DETECT_MODULE_RUN(IN, ...)                                         \
  INSTANTIATE_MODULE_RUN(DetectModule, const std::vector<IN>&, std::vector<VecBoxF>&); \
  INSTANTIATE_MODULE_RUN(DetectModule, const std::vector<std::shared_ptr<IN>>&,        \
                         const std::function<void(const std::vector<VecBoxF>&)>&);

#define INSTANTIATE_EXTRACT_MODULE_RUN(IN, ...)                                     \
  INSTANTIATE_MODULE_RUN(ExtractModule, const IN&, const VecBoxF&,                  \
                         std::vector<std::map<std::string, VecFloat>>&,             \
                         std::vector<std::map<std::string, VecInt>>&);              \
  INSTANTIATE_MODULE_RUN(ExtractModule, const std::vector<IN>&,                     \
                         std::vector<std::map<std::string, VecFloat>>&,             \
                         std::vector<std::map<std::string, VecInt>>&);              \
  INSTANTIATE_MODULE_RUN(                                                           \
      ExtractModule, const std::vector<std::shared_ptr<IN>>&,                       \
      const std::function<void(const std::vector<std::map<std::string, VecFloat>>&, \
                               const std::vector<std::map<std::string, VecInt>>&)>&);

#define INSTANTIATE_HOI_MODULE_RUN(IN, ...)                                         \
  INSTANTIATE_MODULE_RUN(HoiModule, const std::vector<IN>&, std::vector<VecRelF>&); \
  INSTANTIATE_MODULE_RUN(HoiModule, const std::vector<std::shared_ptr<IN>>&,        \
                         const std::function<void(const std::vector<VecRelF>&)>&);

#define INSTANTIATE_LANDMARK_MODULE_RUN(IN, ...)                                                \
  INSTANTIATE_MODULE_RUN(LandmarkModule, const IN&, const VecBoxF&, std::vector<VecPolygonF>&); \
  INSTANTIATE_MODULE_RUN(LandmarkModule, const std::vector<IN>&, std::vector<VecPolygonF>&);    \
  INSTANTIATE_MODULE_RUN(LandmarkModule, const std::vector<std::shared_ptr<IN>>&,               \
                         const std::function<void(const std::vector<VecPolygonF>&)>&);

#define INSTANTIATE_MAP_MODULE_RUN(IN, ...)                                            \
  INSTANTIATE_MODULE_RUN(MapModule, const IN&, const VecBoxF&, std::vector<cv::Mat>&); \
  INSTANTIATE_MODULE_RUN(MapModule, const std::vector<IN>&, std::vector<cv::Mat>&);    \
  INSTANTIATE_MODULE_RUN(MapModule, const std::vector<std::shared_ptr<IN>>&,           \
                         const std::function<void(const std::vector<cv::Mat>&)>&);

#define INSTANTIATE_OCR_MODULE_RUN(IN, ...)                                                        \
  INSTANTIATE_MODULE_RUN(OCRModule, const IN&, const VecBoxF&, VecString&, std::vector<VecFloat>&, \
                         std::vector<std::map<std::string, VecFloat>>&);                           \
  INSTANTIATE_MODULE_RUN(OCRModule, const std::vector<IN>&, VecString&, std::vector<VecFloat>&,    \
                         std::vector<std::map<std::string, VecFloat>>&);                           \
  INSTANTIATE_MODULE_RUN(                                                                          \
      OCRModule, const std::vector<std::shared_ptr<IN>>&,                                          \
      const std::function<void(const VecString&, const std::vector<VecFloat>&,                     \
                               const std::vector<std::map<std::string, VecFloat>>&)>&);

INSTANTIATE_MODULE(DetectModule);
INSTANTIATE_DETECT_MODULE_RUN(cv::Mat);
#if defined(USE_SMCV)
INSTANTIATE_DETECT_MODULE_RUN(sm_image);
#endif

INSTANTIATE_MODULE(ExtractModule);
INSTANTIATE_EXTRACT_MODULE_RUN(cv::Mat);
#if defined(USE_SMCV)
INSTANTIATE_EXTRACT_MODULE_RUN(sm_image);
#endif

INSTANTIATE_MODULE(HoiModule);
INSTANTIATE_HOI_MODULE_RUN(cv::Mat);

INSTANTIATE_MODULE(LandmarkModule);
INSTANTIATE_LANDMARK_MODULE_RUN(cv::Mat);
#if defined(USE_SMCV)
INSTANTIATE_LANDMARK_MODULE_RUN(sm_image);
#endif

INSTANTIATE_MODULE(MapModule);
INSTANTIATE_MAP_MODULE_RUN(cv::Mat);

INSTANTIATE_MODULE(OCRModule);
INSTANTIATE_OCR_MODULE_RUN(cv::Mat);
#if defined(USE_SMCV)
INSTANTIATE_OCR_MODULE_RUN(sm_image);
#endif

}  // namespace Algorithm
