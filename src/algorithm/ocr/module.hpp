#ifndef SRC_ALGORITHM_OCR_MODULE_HPP_
#define SRC_ALGORITHM_OCR_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

struct OCRObject {
  std::string content;
  VecFloat scores;
  std::map<std::string, VecFloat> values;
};

using CallbackFunc =
    std::function<void(const VecString&, const std::vector<VecFloat>&,
                       const std::vector<std::map<std::string, VecFloat>>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using OCRExchange = IMethodExchange<CallbackFunc, OCRObject>;

class IOCRMethod : public IMethod {
 public:
  explicit IOCRMethod(const Argument& argument) : IMethod(argument) {}

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<OCRObject>* Gobjects) = 0;

#if defined(USE_SMCV)
  virtual void Predict(const std::vector<sm_image>& im_srcs,
                       std::vector<OCRObject>* Gobjects) = 0;
#endif

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto ocr_exchange = std::dynamic_pointer_cast<OCRExchange>(exchange);
    CHECK_NOTNULL(ocr_exchange);

    objects_.insert(objects_.end(), ocr_exchange->results.begin(),
                    ocr_exchange->results.end());

    if (ocr_exchange->callback_func) {
      CHECK_EQ(objects_.size(), ocr_exchange->num_input);
      VecString contents;
      std::vector<VecFloat> scores;
      std::vector<std::map<std::string, VecFloat>> values;
      for (auto& object : objects_) {
        contents.push_back(std::move(object.content));
        scores.push_back(std::move(object.scores));
        values.push_back(std::move(object.values));
      }
      ocr_exchange->callback_func(contents, scores, values);
      objects_.clear();
    }

    return exchange;
  }

  std::vector<OCRObject> objects_;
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

  DECLARE_MODULE_RUN_FUNCTION(
      const cv::Mat& im_mat, const VecBoxF& boxes, VecString& Gcontents,
      std::vector<VecFloat>& Gscores,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<cv::Mat>& im_mats, VecString& Gcontents,
      std::vector<VecFloat>& Gscores,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
      const CallbackFunc& callback_func);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(
      const sm_image& im_src, const VecBoxF& boxes, VecString& Gcontents,
      std::vector<VecFloat>& Gscores,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<sm_image>& im_srcs, VecString& Gcontents,
      std::vector<VecFloat>& Gscores,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<sm_image>>& im_srcs,
      const CallbackFunc& callback_func);
#endif

 private:
  std::shared_ptr<IOCRMethod> method_ = nullptr;
};

#define DEFINE_OCR_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(OCRModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_MODULE_HPP_
