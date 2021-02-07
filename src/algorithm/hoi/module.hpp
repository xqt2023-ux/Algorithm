#ifndef SRC_ALGORITHM_HOI_MODULE_HPP_
#define SRC_ALGORITHM_HOI_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class IHoiMethod : public IMethod {
 public:
  explicit IHoiMethod(const Argument& argument) : IMethod(argument) {}

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<VecRelF>* Grels) = 0;

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       const std::vector<void*>& im_data,
                       std::vector<VecRelF>* Grels) {
    LOG(FATAL) << "Using device data to predict is not implement";
  }
};

#define REGISTER_HOI_METHOD(name, ...) REGISTER_METHOD(Hoi(name), __VA_ARGS__)

class HoiModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Hoi);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              std::vector<VecRelF>& Grels);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              const std::vector<void*>& im_data,
                              std::vector<VecRelF>& Grels);

 private:
  std::shared_ptr<IHoiMethod> method_ = nullptr;
};

#define DEFINE_HOI_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(HoiModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_HOI_MODULE_HPP_
