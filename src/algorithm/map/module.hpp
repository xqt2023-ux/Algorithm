#ifndef SRC_ALGORITHM_MAP_MODULE_HPP_
#define SRC_ALGORITHM_MAP_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class IMapMethod : public IMethod {
 public:
  explicit IMapMethod(const Shadow::ArgumentHelper& arguments)
      : IMethod(arguments) {}
  ~IMapMethod() override = default;

  static std::string GetModuleName() { return "Map"; }

  virtual void Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<cv::Mat>* maps) = 0;

  DISABLE_COPY_AND_ASSIGN(IMapMethod);
};

#define REGISTER_MAP_METHOD(name, ...) REGISTER_METHOD(Map(name), __VA_ARGS__)

class MapModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Map);

  DECLARE_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                              std::vector<cv::Mat>& maps);

  DECLARE_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                              std::vector<cv::Mat>& maps);

 private:
  std::shared_ptr<IMapMethod> method_ = nullptr;
};

#define DEFINE_MAP_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(MapModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_MAP_MODULE_HPP_
