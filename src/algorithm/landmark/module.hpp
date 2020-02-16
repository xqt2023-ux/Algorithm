#ifndef SRC_ALGORITHM_LANDMARK_MODULE_HPP
#define SRC_ALGORITHM_LANDMARK_MODULE_HPP

#include "algorithm/method.hpp"

namespace Algorithm {

class ILandmarkMethod : public IMethod {
 public:
  explicit ILandmarkMethod(const Shadow::ArgumentHelper &arguments)
      : IMethod(arguments) {}
  ~ILandmarkMethod() override = default;

  static std::string GetModuleName() { return "Landmark"; }

  virtual void Predict(const std::vector<cv::Mat> &im_mats,
                       std::vector<VecPolygonF> *Gpolygons) = 0;

  DISABLE_COPY_AND_ASSIGN(ILandmarkMethod);
};

#define REGISTER_LANDMARK_METHOD(name, ...) \
  REGISTER_METHOD(Landmark(name), __VA_ARGS__)

class LandmarkModule {
 public:
  LandmarkModule(const tron::MetaNetParam &meta_net_param,
                 const Argument &arguments) {
    method_ = std::dynamic_pointer_cast<ILandmarkMethod>(CreateMethod(
        ILandmarkMethod::GetModuleName(), meta_net_param, arguments));
  }

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat &im_mat, const VecBoxF &boxes,
                              std::vector<VecPolygonF> &Gpolygons);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat> &im_mats,
                              std::vector<VecPolygonF> &Gpolygons);

 private:
  std::shared_ptr<ILandmarkMethod> method_ = nullptr;
};

#define DEFINE_LANDMARK_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(LandmarkModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_MODULE_HPP
