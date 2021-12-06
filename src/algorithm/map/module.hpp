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

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<cv::Mat>* maps) = 0;

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto map_exchange = std::dynamic_pointer_cast<MapExchange>(exchange);
    CHECK_NOTNULL(map_exchange);

    maps_.insert(maps_.end(), map_exchange->results.begin(),
                 map_exchange->results.end());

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

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                              std::vector<cv::Mat>& maps);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              std::vector<cv::Mat>& maps);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
      const CallbackFunc& callback_func);

 private:
  std::shared_ptr<IMapMethod> method_ = nullptr;
};

#define DEFINE_MAP_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(MapModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_MAP_MODULE_HPP_
