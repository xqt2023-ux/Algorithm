#ifndef SRC_ALGORITHM_LANDMARK_MODULE_HPP_
#define SRC_ALGORITHM_LANDMARK_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

using CallbackFunc = std::function<void(const std::vector<VecPolygonF>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using LandmarkExchange = IMethodExchange<CallbackFunc, VecPolygonF>;

class ILandmarkMethod : public IMethod {
 public:
  explicit ILandmarkMethod(const Argument& argument) : IMethod(argument) {}

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto landmark_exchange = std::dynamic_pointer_cast<LandmarkExchange>(exchange);
    CHECK_NOTNULL(landmark_exchange);

    for (int n = 0; n < landmark_exchange->batch_size; ++n) {
      const auto& im_size = landmark_exchange->im_sizes[n];
      for (auto& polygon : landmark_exchange->results[n]) {
        for (auto& point : polygon.points) {
          point.x = Util::constrain(0.f, im_size.w - 1.f, point.x);
          point.y = Util::constrain(0.f, im_size.h - 1.f, point.y);
        }
      }
    }

    polygons_.insert(polygons_.end(), landmark_exchange->results.begin(),
                     landmark_exchange->results.end());

    if (landmark_exchange->callback_func) {
      CHECK_EQ(polygons_.size(), landmark_exchange->num_input);
      landmark_exchange->callback_func(polygons_);
      polygons_.clear();
    }

    return exchange;
  }

  std::vector<VecPolygonF> polygons_;
};

#define REGISTER_LANDMARK_METHOD(name, ...) REGISTER_METHOD(Landmark(name), __VA_ARGS__)

class LandmarkModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Landmark);

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const T& input, const VecBoxF& boxes,
                              std::vector<VecPolygonF>& Gpolygons) {
    Run(ConvertInputs(input, boxes), Gpolygons);
  }

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<T>& inputs, std::vector<VecPolygonF>& Gpolygons) {
    std::promise<void> barrier;
    const CallbackFunc& callback_func = [&Gpolygons,
                                         &barrier](const std::vector<VecPolygonF>& Gpolygons_cb) {
      Gpolygons = Gpolygons_cb;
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

#define TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(...) \
  TEMPLATE_MODULE_RUN_FUNCTION(LandmarkModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_MODULE_HPP_
