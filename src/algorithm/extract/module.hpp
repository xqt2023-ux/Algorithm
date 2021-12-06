#ifndef SRC_ALGORITHM_EXTRACT_MODULE_HPP_
#define SRC_ALGORITHM_EXTRACT_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

using CallbackFunc =
    std::function<void(const std::vector<std::map<std::string, VecFloat>>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using ExtractExchange =
    IMethodExchange<CallbackFunc, std::map<std::string, VecFloat>>;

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

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto extract_exchange =
        std::dynamic_pointer_cast<ExtractExchange>(exchange);
    CHECK_NOTNULL(extract_exchange);

    values_.insert(values_.end(), extract_exchange->results.begin(),
                   extract_exchange->results.end());

    if (extract_exchange->callback_func) {
      CHECK_EQ(values_.size(), extract_exchange->num_input);
      extract_exchange->callback_func(values_);
      values_.clear();
    }

    return exchange;
  }

  std::vector<std::map<std::string, VecFloat>> values_;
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

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
      const CallbackFunc& callback_func);

#if defined(USE_SMCV)
  DECLARE_MODULE_RUN_FUNCTION(
      const sm_image& im_src, const VecBoxF& boxes,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<sm_image>& im_srcs,
      std::vector<std::map<std::string, VecFloat>>& Gvalues);

  DECLARE_MODULE_RUN_FUNCTION(
      const std::vector<std::shared_ptr<sm_image>>& im_srcs,
      const CallbackFunc& callback_func);
#endif

 private:
  std::shared_ptr<IExtractMethod> method_ = nullptr;
};

#define DEFINE_EXTRACT_MODULE_RUN_FUNCTION(...) \
  DEFINE_MODULE_RUN_FUNCTION(ExtractModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_MODULE_HPP_
