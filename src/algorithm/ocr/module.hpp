#ifndef SRC_ALGORITHM_OCR_MODULE_HPP_
#define SRC_ALGORITHM_OCR_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

struct OCRObject {
  std::string content;
  VecFloat scores;
};

class IOCRMethod : public IMethod {
 public:
  explicit IOCRMethod(const Argument& argument) : IMethod(argument) {}

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<OCRObject>* objects) = 0;

#if defined(USE_SMCV)
  virtual void Predict(const std::vector<sm_image>& im_srcs,
                       std::vector<OCRObject>* objects) = 0;
#endif
};

#define REGISTER_OCR_METHOD(name, ...) REGISTER_METHOD(OCR(name), __VA_ARGS__)

class OCRModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(OCR);

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                              VecString& Gcontents,
                              std::vector<VecFloat>& Gscores);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              VecString& Gcontents,
                              std::vector<VecFloat>& Gscores);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(const sm_image& im_src, const VecBoxF& boxes,
                              VecString& Gcontents,
                              std::vector<VecFloat>& Gscores);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                              VecString& Gcontents,
                              std::vector<VecFloat>& Gscores);
#endif

 private:
  std::shared_ptr<IOCRMethod> method_ = nullptr;
};

#define DEFINE_OCR_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(OCRModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_MODULE_HPP_
