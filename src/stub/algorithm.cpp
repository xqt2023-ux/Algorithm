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

bool Argument::HasArgument(const std::string&) const {
  ALGORITHM_STUB_IMPL;
  return false;
}

#define INSTANTIATE_GET_ADD_ARGUMENT(T)                                  \
  template <>                                                            \
  T Argument::GetSingleArgument<T>(const std::string&, const T&) const { \
    ALGORITHM_STUB_IMPL;                                                 \
    return T{};                                                          \
  }                                                                      \
  template <>                                                            \
  std::vector<T> Argument::GetRepeatedArgument<T>(                       \
      const std::string&, const std::vector<T>&) const {                 \
    ALGORITHM_STUB_IMPL;                                                 \
    return std::vector<T>{};                                             \
  }                                                                      \
  template <>                                                            \
  void Argument::AddSingleArgument<T>(const std::string&, const T&) {    \
    ALGORITHM_STUB_IMPL;                                                 \
  }                                                                      \
  template <>                                                            \
  void Argument::AddRepeatedArgument<T>(const std::string&,              \
                                        const std::vector<T>&) {         \
    ALGORITHM_STUB_IMPL;                                                 \
  }

INSTANTIATE_GET_ADD_ARGUMENT(float);
INSTANTIATE_GET_ADD_ARGUMENT(int);
INSTANTIATE_GET_ADD_ARGUMENT(bool);
INSTANTIATE_GET_ADD_ARGUMENT(std::string);
#undef INSTANTIATE_GET_ADD_ARGUMENT

std::ostream& operator<<(std::ostream& os, const Argument&) {
  ALGORITHM_STUB_IMPL;
  return os;
}

}  // namespace Algorithm

namespace Algorithm {

#define INSTANTIATE_MODULE(M)                                           \
  template <>                                                           \
  ModuleHandle<M>::ModuleHandle(const void*, int, const Argument&) {    \
    ALGORITHM_STUB_IMPL;                                                \
  }                                                                     \
  template <>                                                           \
  template <>                                                           \
  void ModuleHandle<M>::Run(const std::string&,                         \
                            const std::shared_ptr<IPipeLine>&) {        \
    ALGORITHM_STUB_IMPL;                                                \
  }                                                                     \
  template <>                                                           \
  template <>                                                           \
  void ModuleHandle<M>::Run(const std::string&,                         \
                            const std::shared_ptr<IProfiler>&) {        \
    ALGORITHM_STUB_IMPL;                                                \
  }                                                                     \
  template <>                                                           \
  template <>                                                           \
  void ModuleHandle<M>::Run(const std::string&, Argument&) {            \
    ALGORITHM_STUB_IMPL;                                                \
  }                                                                     \
  template <>                                                           \
  template <>                                                           \
  void ModuleHandle<M>::Run(const std::string&, VecString&) {           \
    ALGORITHM_STUB_IMPL;                                                \
  }                                                                     \
  template <>                                                           \
  template <>                                                           \
  void ModuleHandle<M>::Run(const std::string&, std::vector<VecInt>&) { \
    ALGORITHM_STUB_IMPL;                                                \
  }                                                                     \
  template <>                                                           \
  template <>                                                           \
  void ModuleHandle<M>::Run(const std::string&, std::string&) {         \
    ALGORITHM_STUB_IMPL;                                                \
  }

#define INSTANTIATE_MODULE_RUN(M, ...)     \
  template <>                              \
  template <>                              \
  void ModuleHandle<M>::Run(__VA_ARGS__) { \
    ALGORITHM_STUB_IMPL;                   \
  }

INSTANTIATE_MODULE(DetectModule);
INSTANTIATE_MODULE_RUN(DetectModule, const std::vector<cv::Mat>&,
                       std::vector<VecBoxF>&);
INSTANTIATE_MODULE_RUN(DetectModule, const std::vector<cv::Mat>&,
                       const std::vector<void*>&, std::vector<VecBoxF>&);
INSTANTIATE_MODULE_RUN(DetectModule,
                       const std::vector<std::shared_ptr<cv::Mat>>&,
                       const std::function<void(const std::vector<VecBoxF>&)>&);
#if defined(USE_SMCV)
INSTANTIATE_MODULE_RUN(DetectModule, const std::vector<sm_image>&,
                       std::vector<VecBoxF>&);
INSTANTIATE_MODULE_RUN(DetectModule,
                       const std::vector<std::shared_ptr<sm_image>>&,
                       const std::function<void(const std::vector<VecBoxF>&)>&);
#endif

INSTANTIATE_MODULE(ExtractModule);
INSTANTIATE_MODULE_RUN(ExtractModule, const cv::Mat&, const VecBoxF&,
                       std::vector<std::map<std::string, VecFloat>>&);
INSTANTIATE_MODULE_RUN(ExtractModule, const std::vector<cv::Mat>&,
                       std::vector<std::map<std::string, VecFloat>>&);
INSTANTIATE_MODULE_RUN(ExtractModule, const cv::Mat&, const VecBoxF&,
                       std::vector<std::map<std::string, VecFloat>>&,
                       std::vector<std::map<std::string, VecInt>>&);
INSTANTIATE_MODULE_RUN(ExtractModule, const std::vector<cv::Mat>&,
                       std::vector<std::map<std::string, VecFloat>>&,
                       std::vector<std::map<std::string, VecInt>>&);
INSTANTIATE_MODULE_RUN(
    ExtractModule, const std::vector<std::shared_ptr<cv::Mat>>&,
    const std::function<
        void(const std::vector<std::map<std::string, VecFloat>>&,
             const std::vector<std::map<std::string, VecInt>>&)>&);
#if defined(USE_SMCV)
INSTANTIATE_MODULE_RUN(ExtractModule, const sm_image&, const VecBoxF&,
                       std::vector<std::map<std::string, VecFloat>>&,
                       std::vector<std::map<std::string, VecInt>>&);
INSTANTIATE_MODULE_RUN(ExtractModule, const std::vector<sm_image>&,
                       std::vector<std::map<std::string, VecFloat>>&,
                       std::vector<std::map<std::string, VecInt>>&);
INSTANTIATE_MODULE_RUN(
    ExtractModule, const std::vector<std::shared_ptr<sm_image>>&,
    const std::function<
        void(const std::vector<std::map<std::string, VecFloat>>&,
             const std::vector<std::map<std::string, VecInt>>&)>&);
#endif

INSTANTIATE_MODULE(HoiModule);
INSTANTIATE_MODULE_RUN(HoiModule, const std::vector<cv::Mat>&,
                       std::vector<VecRelF>&);
INSTANTIATE_MODULE_RUN(HoiModule, const std::vector<cv::Mat>&,
                       const std::vector<void*>&, std::vector<VecRelF>&);
INSTANTIATE_MODULE_RUN(HoiModule, const std::vector<std::shared_ptr<cv::Mat>>&,
                       const std::function<void(const std::vector<VecRelF>&)>&);

INSTANTIATE_MODULE(LandmarkModule);
INSTANTIATE_MODULE_RUN(LandmarkModule, const cv::Mat&, const VecBoxF&,
                       std::vector<VecPolygonF>&);
INSTANTIATE_MODULE_RUN(LandmarkModule, const std::vector<cv::Mat>&,
                       std::vector<VecPolygonF>&);
INSTANTIATE_MODULE_RUN(
    LandmarkModule, const std::vector<std::shared_ptr<cv::Mat>>&,
    const std::function<void(const std::vector<VecPolygonF>&)>&);
#if defined(USE_SMCV)
INSTANTIATE_MODULE_RUN(LandmarkModule, const sm_image&, const VecBoxF&,
                       std::vector<VecPolygonF>&);
INSTANTIATE_MODULE_RUN(LandmarkModule, const std::vector<sm_image>&,
                       std::vector<VecPolygonF>&);
INSTANTIATE_MODULE_RUN(
    LandmarkModule, const std::vector<std::shared_ptr<sm_image>>&,
    const std::function<void(const std::vector<VecPolygonF>&)>&);
#endif

INSTANTIATE_MODULE(MapModule);
INSTANTIATE_MODULE_RUN(MapModule, const cv::Mat&, const VecBoxF&,
                       std::vector<cv::Mat>&);
INSTANTIATE_MODULE_RUN(MapModule, const std::vector<cv::Mat>&,
                       std::vector<cv::Mat>&);
INSTANTIATE_MODULE_RUN(MapModule, const std::vector<std::shared_ptr<cv::Mat>>&,
                       const std::function<void(const std::vector<cv::Mat>&)>&);

INSTANTIATE_MODULE(OCRModule);
INSTANTIATE_MODULE_RUN(OCRModule, const cv::Mat&, const VecBoxF&, VecString&,
                       std::vector<VecFloat>&);
INSTANTIATE_MODULE_RUN(OCRModule, const std::vector<cv::Mat>&, VecString&,
                       std::vector<VecFloat>&);
INSTANTIATE_MODULE_RUN(OCRModule, const cv::Mat&, const VecBoxF&, VecString&,
                       std::vector<VecFloat>&,
                       std::vector<std::map<std::string, VecFloat>>&);
INSTANTIATE_MODULE_RUN(OCRModule, const std::vector<cv::Mat>&, VecString&,
                       std::vector<VecFloat>&,
                       std::vector<std::map<std::string, VecFloat>>&);
INSTANTIATE_MODULE_RUN(
    OCRModule, const std::vector<std::shared_ptr<cv::Mat>>&,
    const std::function<
        void(const VecString&, const std::vector<VecFloat>&,
             const std::vector<std::map<std::string, VecFloat>>&)>&);
#if defined(USE_SMCV)
INSTANTIATE_MODULE_RUN(OCRModule, const sm_image&, const VecBoxF&, VecString&,
                       std::vector<VecFloat>&,
                       std::vector<std::map<std::string, VecFloat>>&);
INSTANTIATE_MODULE_RUN(OCRModule, const std::vector<sm_image>&, VecString&,
                       std::vector<VecFloat>&,
                       std::vector<std::map<std::string, VecFloat>>&);
INSTANTIATE_MODULE_RUN(
    OCRModule, const std::vector<std::shared_ptr<sm_image>>&,
    const std::function<
        void(const VecString&, const std::vector<VecFloat>&,
             const std::vector<std::map<std::string, VecFloat>>&)>&);
#endif

}  // namespace Algorithm
