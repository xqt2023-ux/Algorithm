#ifndef SRC_ALGORITHM_EXTRACT_MODULE_HPP
#define SRC_ALGORITHM_EXTRACT_MODULE_HPP

#include "algorithm/method.hpp"

namespace Algorithm {

class IExtractMethod : public IMethod {
 public:
  explicit IExtractMethod(const Shadow::ArgumentHelper &arguments)
      : IMethod(arguments) {}
  ~IExtractMethod() override = default;

  static std::string GetModuleName() { return "Extract"; }

  virtual void Predict(
      const std::vector<cv::Mat> &im_mats,
      std::vector<std::map<std::string, VecFloat>> *Gvalues) = 0;

  DISABLE_COPY_AND_ASSIGN(IExtractMethod);
};

#define REGISTER_EXTRACT_METHOD(name, ...) \
  REGISTER_METHOD(Extract(name), __VA_ARGS__)

class ExtractModule {
 public:
  ExtractModule(const tron::MetaNetParam &meta_net_param,
                const Argument &arguments) {
    method_ = std::dynamic_pointer_cast<IExtractMethod>(CreateMethod(
        IExtractMethod::GetModuleName(), meta_net_param, arguments));
  }

  DECLARE_MODULE_RUN_FUNCTION(
      const cv::Mat &im_mat, const VecBoxF &boxes,
      std::vector<std::map<std::string, VecFloat>> &Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<cv::Mat> &im_mats,
      std::vector<std::map<std::string, VecFloat>> &Gvalues);

 private:
  std::shared_ptr<IExtractMethod> method_ = nullptr;
};

#define DEFINE_EXTRACT_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(ExtractModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_MODULE_HPP
