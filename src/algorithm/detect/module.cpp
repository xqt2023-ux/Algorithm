#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(DetectModule);

DEFINE_DETECT_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                                  std::vector<VecBoxF>& Gboxes) {
  Gboxes.clear();

  method_->Predict(im_mats, &Gboxes);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& object : Gboxes[n]) {
      Helper::Clip(object, &object, 0.f, 0.f, im_w - 1.f, im_h - 1.f);
    }
  }
}

DEFINE_DETECT_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                                  const std::vector<void*>& im_data,
                                  std::vector<VecBoxF>& Gboxes) {
  Gboxes.clear();

  CHECK_EQ(im_mats.size(), im_data.size());

  method_->Predict(im_mats, im_data, &Gboxes);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& object : Gboxes[n]) {
      Helper::Clip(object, &object, 0.f, 0.f, im_w - 1.f, im_h - 1.f);
    }
  }
}

DEFINE_DETECT_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_mats, callback_func);
}

DEFINE_DETECT_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
    const std::vector<std::shared_ptr<void>>& im_data,
    const CallbackFunc& callback_func) {
  CHECK_EQ(im_mats.size(), im_data.size());
  std::vector<std::pair<std::shared_ptr<cv::Mat>, std::shared_ptr<void>>>
      inputs;
  for (int n = 0; n < im_mats.size(); ++n) {
    inputs.emplace_back(im_mats[n], im_data[n]);
  }
  method_->PredictAsync(inputs, callback_func);
}

#if defined(USE_SMCV)
DEFINE_DETECT_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                                  std::vector<VecBoxF>& Gboxes) {
  Gboxes.clear();

  method_->Predict(im_srcs, &Gboxes);

  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    int im_h = im_src.height, im_w = im_src.width;
    for (auto& object : Gboxes[n]) {
      Helper::Clip(object, &object, 0.f, 0.f, im_w - 1.f, im_h - 1.f);
    }
  }
}

DEFINE_DETECT_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<sm_image>>& im_srcs,
    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_srcs, callback_func);
}
#endif

}  // namespace Algorithm
