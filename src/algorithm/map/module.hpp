#ifndef SRC_ALGORITHM_MAP_MODULE_HPP_
#define SRC_ALGORITHM_MAP_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

using CallbackFunc = std::function<void(const std::vector<cv::Mat>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using MapExchange = IMethodExchange<CallbackFunc, cv::Mat>;

class IMapMethod : public IMethod {
 public:
  explicit IMapMethod(const Argument& argument) : IMethod(argument) {}

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto map_exchange = std::dynamic_pointer_cast<MapExchange>(exchange);
    CHECK_NOTNULL(map_exchange);

    maps_.insert(maps_.end(), map_exchange->results.begin(), map_exchange->results.end());

    if (map_exchange->callback_func) {
      CHECK_EQ(maps_.size(), map_exchange->num_input);
      map_exchange->callback_func(maps_);
      maps_.clear();
    }

    return exchange;
  }

  std::vector<cv::Mat> maps_;
};

#define REGISTER_MAP_METHOD(name, ...) REGISTER_METHOD(Map(name), __VA_ARGS__)

class MapModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Map);

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const T& input, const VecBoxF& boxes, std::vector<cv::Mat>& maps) {
    Run(ConvertInputs(input, boxes), maps);
  }

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<T>& inputs, std::vector<cv::Mat>& maps) {
    std::promise<void> barrier;
    const CallbackFunc& callback_func = [&maps, &barrier](const std::vector<cv::Mat>& maps_cb) {
      maps = maps_cb;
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

#define TEMPLATE_MAP_MODULE_RUN_FUNCTION(...) TEMPLATE_MODULE_RUN_FUNCTION(MapModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_MAP_MODULE_HPP_
