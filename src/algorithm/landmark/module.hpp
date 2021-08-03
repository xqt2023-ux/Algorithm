#ifndef SRC_ALGORITHM_LANDMARK_MODULE_HPP_
#define SRC_ALGORITHM_LANDMARK_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class ILandmarkMethod : public IMethod {
 public:
  explicit ILandmarkMethod(const Argument& argument) : IMethod(argument) {}

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<VecPolygonF>* Gpolygons) = 0;

#if defined(USE_SMCV)
  virtual void Predict(const std::vector<sm_image>& im_srcs,
                       std::vector<VecPolygonF>* Gpolygons) = 0;
#endif
};

#define REGISTER_LANDMARK_METHOD(name, ...) \
  REGISTER_METHOD(Landmark(name), __VA_ARGS__)

class LandmarkModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Landmark);

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                              std::vector<VecPolygonF>& Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              std::vector<VecPolygonF>& Gpolygons);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(const sm_image& im_src, const VecBoxF& boxes,
                              std::vector<VecPolygonF>& Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                              std::vector<VecPolygonF>& Gpolygons);
#endif

 private:
  std::shared_ptr<ILandmarkMethod> method_ = nullptr;
};

#define DEFINE_LANDMARK_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(LandmarkModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_MODULE_HPP_
