#ifndef SRC_ALGORITHM_DETECT_MODULE_HPP_
#define SRC_ALGORITHM_DETECT_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class IDetectMethod : public IMethod {
 public:
  explicit IDetectMethod(const Shadow::ArgumentHelper& arguments)
      : IMethod(arguments) {}
  ~IDetectMethod() override = default;

  static std::string GetModuleName() { return "Detect"; }

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<VecBoxF>* Gboxes) = 0;

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       const std::vector<void*>& im_data,
                       std::vector<VecBoxF>* Gboxes) {
    LOG(FATAL) << "Using device data to predict is not implement";
  };

  DISABLE_COPY_AND_ASSIGN(IDetectMethod);
};

#define REGISTER_DETECT_METHOD(name, ...) \
  REGISTER_METHOD(Detect(name), __VA_ARGS__)

class DetectModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Detect);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              std::vector<VecBoxF>& Gboxes);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              const std::vector<void*>& im_data,
                              std::vector<VecBoxF>& Gboxes);

 private:
  std::shared_ptr<IDetectMethod> method_ = nullptr;
};

#define DEFINE_DETECT_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(DetectModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_MODULE_HPP_
