#ifndef SRC_ALGORITHM_OCR_MODULE_HPP
#define SRC_ALGORITHM_OCR_MODULE_HPP

#include "algorithm/method.hpp"

namespace Algorithm {

struct OCRObject {
  std::string content;
  VecFloat scores;
};

class IOCRMethod : public IMethod {
 public:
  explicit IOCRMethod(const Shadow::ArgumentHelper &arguments)
      : IMethod(arguments) {}
  ~IOCRMethod() override = default;

  static std::string GetModuleName() { return "OCR"; }

  virtual void Predict(const std::vector<cv::Mat> &im_mats,
                       std::vector<OCRObject> *objects) = 0;

  DISABLE_COPY_AND_ASSIGN(IOCRMethod);
};

#define REGISTER_OCR_METHOD(name, ...) REGISTER_METHOD(OCR(name), __VA_ARGS__)

class OCRModule {
 public:
  OCRModule(const tron::MetaNetParam &meta_net_param,
            const Argument &arguments) {
    method_ = std::dynamic_pointer_cast<IOCRMethod>(
        CreateMethod(IOCRMethod::GetModuleName(), meta_net_param, arguments));
  }

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat &im_mat, const VecBoxF &boxes,
                              VecString &Gcontents,
                              std::vector<VecFloat> &Gscores);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat> &im_mats,
                              VecString &Gcontents,
                              std::vector<VecFloat> &Gscores);

 private:
  std::shared_ptr<IOCRMethod> method_ = nullptr;
};

#define DEFINE_OCR_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(OCRModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_MODULE_HPP
