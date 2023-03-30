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

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<VecPolygonF>* Gpolygons) = 0;

#if defined(USE_SMCV)
  virtual void Predict(const std::vector<sm_image>& im_srcs,
                       std::vector<VecPolygonF>* Gpolygons) = 0;
#endif

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto landmark_exchange = std::dynamic_pointer_cast<LandmarkExchange>(exchange);
    CHECK_NOTNULL(landmark_exchange);

    polygons_.insert(polygons_.end(), landmark_exchange->results.begin(),
                     landmark_exchange->results.end());

    if (landmark_exchange->callback_func) {
      CHECK_EQ(polygons_.size(), landmark_exchange->num_input);
      for (int n = 0; n < polygons_.size(); ++n) {
        const auto& im_size = landmark_exchange->im_sizes[n];
        for (auto& polygon : polygons_[n]) {
          for (auto& point : polygon.points) {
            point.x = Util::constrain(0.f, im_size.w - 1.f, point.x);
            point.y = Util::constrain(0.f, im_size.h - 1.f, point.y);
          }
        }
      }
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

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                              std::vector<VecPolygonF>& Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              std::vector<VecPolygonF>& Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
                              const CallbackFunc& callback_func);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(const sm_image& im_src, const VecBoxF& boxes,
                              std::vector<VecPolygonF>& Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                              std::vector<VecPolygonF>& Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>& im_srcs,
                              const CallbackFunc& callback_func);
#endif

 private:
  std::shared_ptr<ILandmarkMethod> method_ = nullptr;
};

#define DEFINE_LANDMARK_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(LandmarkModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_MODULE_HPP_
