#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(ExtractModule);

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const cv::Mat& im_mat, const VecBoxF& boxes,
    std::vector<std::map<std::string, VecFloat>>& Gvalues) {
  std::vector<std::map<std::string, VecInt>> Gshapes;
  Run(im_mat, boxes, Gvalues, Gshapes);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<cv::Mat>& im_mats,
    std::vector<std::map<std::string, VecFloat>>& Gvalues) {
  std::vector<std::map<std::string, VecInt>> Gshapes;
  Run(im_mats, Gvalues, Gshapes);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const cv::Mat& im_mat, const VecBoxF& boxes,
    std::vector<std::map<std::string, VecFloat>>& Gvalues,
    std::vector<std::map<std::string, VecInt>>& Gshapes) {
  std::vector<cv::Mat> im_mats;
  for (const auto& box : boxes) {
    const auto& rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  Run(im_mats, Gvalues, Gshapes);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<cv::Mat>& im_mats,
    std::vector<std::map<std::string, VecFloat>>& Gvalues,
    std::vector<std::map<std::string, VecInt>>& Gshapes) {
  Gvalues.clear(), Gvalues.reserve(im_mats.size());
  Gshapes.clear(), Gshapes.reserve(im_mats.size());

  method_->Predict(im_mats, &Gvalues, &Gshapes);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_mats, callback_func);
}

#if defined(USE_SMCV)
DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const sm_image& im_src, const VecBoxF& boxes,
    std::vector<std::map<std::string, VecFloat>>& Gvalues,
    std::vector<std::map<std::string, VecInt>>& Gshapes) {
  std::vector<sm_image> im_srcs;
  for (const auto& box : boxes) {
    im_srcs.push_back(shallow_crop_sm_image(im_src, box.rect<int>()));
  }

  Run(im_srcs, Gvalues, Gshapes);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<sm_image>& im_srcs,
    std::vector<std::map<std::string, VecFloat>>& Gvalues,
    std::vector<std::map<std::string, VecInt>>& Gshapes) {
  Gvalues.clear(), Gvalues.reserve(im_srcs.size());
  Gshapes.clear(), Gshapes.reserve(im_srcs.size());

  method_->Predict(im_srcs, &Gvalues, &Gshapes);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<sm_image>>& im_srcs,
    const std::function<void(
        const std::vector<std::map<std::string, VecFloat>>&)>& callback_func) {
  CallbackFunc func =
      [callback_func](
          const std::vector<std::map<std::string, VecFloat>>& Gvalues,
          const std::vector<std::map<std::string, VecInt>>& Gshapes) {
        callback_func(Gvalues);
      };
  method_->PredictAsync(im_srcs, func);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<sm_image>>& im_srcs,
    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_srcs, callback_func);
}
#endif

}  // namespace Algorithm
