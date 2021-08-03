#ifndef SRC_ALGORITHM_EXTRACT_MODULE_HPP_
#define SRC_ALGORITHM_EXTRACT_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class IExtractMethod : public IMethod {
 public:
  explicit IExtractMethod(const Argument& argument) : IMethod(argument) {}

  virtual void Predict(
      const std::vector<cv::Mat>& im_mats,
      std::vector<std::map<std::string, VecFloat>>* Gvalues) = 0;

#if defined(USE_SMCV)
  virtual void Predict(
      const std::vector<sm_image>& im_srcs,
      std::vector<std::map<std::string, VecFloat>>* Gvalues) = 0;
#endif
};

#define REGISTER_EXTRACT_METHOD(name, ...) \
  REGISTER_METHOD(Extract(name), __VA_ARGS__)

class ExtractModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Extract);

  DECLARE_MODULE_RUN_FUNCTION(
      const cv::Mat& im_mat, const VecBoxF& boxes,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<cv::Mat>& im_mats,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(
      const sm_image& im_src, const VecBoxF& boxes,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<sm_image>& im_srcs,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);
#endif

 private:
  std::shared_ptr<IExtractMethod> method_ = nullptr;
};

#define DEFINE_EXTRACT_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(ExtractModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_MODULE_HPP_
