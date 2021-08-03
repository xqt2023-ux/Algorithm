#ifndef SRC_ALGORITHM_DETECT_MODULE_HPP_
#define SRC_ALGORITHM_DETECT_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class IDetectMethod : public IMethod {
 public:
  explicit IDetectMethod(const Argument& argument) : IMethod(argument) {}

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<VecBoxF>* Gboxes) = 0;

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       const std::vector<void*>& im_data,
                       std::vector<VecBoxF>* Gboxes) = 0;

#if defined(USE_SMCV)
  virtual void Predict(const std::vector<sm_image>& im_srcs,
                       std::vector<VecBoxF>* Gboxes) = 0;
#endif

 protected:
  std::shared_ptr<void> device_data_ = nullptr;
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
#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                              std::vector<VecBoxF>& Gboxes);
#endif

 private:
  std::shared_ptr<IDetectMethod> method_ = nullptr;
};

#define DEFINE_DETECT_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(DetectModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_MODULE_HPP_
