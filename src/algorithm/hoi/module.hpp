#ifndef SRC_ALGORITHM_HOI_MODULE_HPP_
#define SRC_ALGORITHM_HOI_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

using CallbackFunc = std::function<void(const std::vector<VecRelF>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using HoiExchange = IMethodExchange<CallbackFunc, VecRelF>;

class IHoiMethod : public IMethod {
 public:
  explicit IHoiMethod(const Argument& argument) : IMethod(argument) {}

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto hoi_exchange = std::dynamic_pointer_cast<HoiExchange>(exchange);
    CHECK_NOTNULL(hoi_exchange);

    for (int n = 0; n < hoi_exchange->batch_size; ++n) {
      const auto& im_size = hoi_exchange->im_sizes[n];
      for (auto& rel : hoi_exchange->results[n]) {
        Helper::Clip(rel.box_sub, &rel.box_sub, 0.f, 0.f, im_size.w - 1.f, im_size.h - 1.f);
        Helper::Clip(rel.box_obj, &rel.box_obj, 0.f, 0.f, im_size.w - 1.f, im_size.h - 1.f);
      }
    }

    rels_.insert(rels_.end(), hoi_exchange->results.begin(), hoi_exchange->results.end());

    if (hoi_exchange->callback_func) {
      CHECK_EQ(rels_.size(), hoi_exchange->num_input);
      hoi_exchange->callback_func(rels_);
      rels_.clear();
    }

    return exchange;
  }

  std::vector<VecRelF> rels_;
};

#define REGISTER_HOI_METHOD(name, ...) REGISTER_METHOD(Hoi(name), __VA_ARGS__)

class HoiModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Hoi);

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<T>& inputs, std::vector<VecRelF>& Grels) {
    std::promise<void> barrier;
    const CallbackFunc& callback_func = [&Grels, &barrier](const std::vector<VecRelF>& Grels_cb) {
      Grels = Grels_cb;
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

#define TEMPLATE_HOI_MODULE_RUN_FUNCTION(...) TEMPLATE_MODULE_RUN_FUNCTION(HoiModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_HOI_MODULE_HPP_
