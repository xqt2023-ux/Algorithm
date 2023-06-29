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

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto detect_exchange = std::dynamic_pointer_cast<DetectExchange>(exchange);
    CHECK_NOTNULL(detect_exchange);

    for (int n = 0; n < detect_exchange->batch_size; ++n) {
      const auto& im_size = detect_exchange->im_sizes[n];
      for (auto& box : detect_exchange->results[n]) {
        Helper::Clip(box, &box, 0.f, 0.f, im_size.w - 1.f, im_size.h - 1.f);
      }
    }

    boxes_.insert(boxes_.end(), detect_exchange->results.begin(), detect_exchange->results.end());

    if (detect_exchange->callback_func) {
      CHECK_EQ(boxes_.size(), detect_exchange->num_input);
      detect_exchange->callback_func(boxes_);
      boxes_.clear();
    }

    return exchange;
  }

  std::vector<VecBoxF> boxes_;
};

#define REGISTER_DETECT_METHOD(name, ...) REGISTER_METHOD(Detect(name), __VA_ARGS__)

class DetectModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Detect);

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<T>& inputs, std::vector<VecBoxF>& Gboxes) {
    std::promise<void> barrier;
    const CallbackFunc& callback_func = [&Gboxes, &barrier](const std::vector<VecBoxF>& Gboxes_cb) {
      Gboxes = Gboxes_cb;
      barrier.set_value();
    };

    method_->PredictAsync(ConvertInputs(inputs), callback_func);

    barrier.get_future().wait();
  }

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<T>>& inputs,
                              const CallbackFunc& callback_func) {
    method_->PredictAsync(inputs, callback_func);
  }
};

#define TEMPLATE_DETECT_MODULE_RUN_FUNCTION(...) \
  TEMPLATE_MODULE_RUN_FUNCTION(DetectModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_MODULE_HPP_
