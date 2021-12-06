#ifndef SRC_ALGORITHM_DETECT_MODULE_HPP_
#define SRC_ALGORITHM_DETECT_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

using CallbackFunc = std::function<void(const std::vector<VecBoxF>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using DetectExchange = IMethodExchange<CallbackFunc, VecBoxF>;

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

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto detect_exchange = std::dynamic_pointer_cast<DetectExchange>(exchange);
    CHECK_NOTNULL(detect_exchange);

    boxes_.insert(boxes_.end(), detect_exchange->results.begin(),
                  detect_exchange->results.end());

    if (detect_exchange->callback_func) {
      CHECK_EQ(boxes_.size(), detect_exchange->num_input);
      for (int n = 0; n < boxes_.size(); ++n) {
        const auto& im_size = detect_exchange->im_sizes[n];
        for (auto& box : boxes_[n]) {
          Helper::Clip(box, &box, 0.f, 0.f, im_size.w - 1.f, im_size.h - 1.f);
        }
      }
      detect_exchange->callback_func(boxes_);
      boxes_.clear();
    }

    return exchange;
  }

  std::vector<VecBoxF> boxes_;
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

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
      const CallbackFunc& callback_func);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
      const std::vector<std::shared_ptr<void>>& im_data,
      const CallbackFunc& callback_func);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                              std::vector<VecBoxF>& Gboxes);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<sm_image>>& im_srcs,
      const CallbackFunc& callback_func);
#endif

 private:
  std::shared_ptr<IDetectMethod> method_ = nullptr;
};

#define DEFINE_DETECT_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(DetectModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_MODULE_HPP_
