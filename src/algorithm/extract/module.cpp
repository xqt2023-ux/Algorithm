#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(ExtractModule);

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const cv::Mat& im_mat, const VecBoxF& boxes,
    std::vector<std::map<std::string, VecFloat>>& Gvalues) {
  Gvalues.clear();

  std::vector<cv::Mat> im_mats;
  for (const auto& box : boxes) {
    const auto& rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  method_->Predict(im_mats, &Gvalues);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<cv::Mat>& im_mats,
    std::vector<std::map<std::string, VecFloat>>& Gvalues) {
  Gvalues.clear();

  method_->Predict(im_mats, &Gvalues);
}

#if defined(USE_SMCV)
DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const sm_image& im_src, const VecBoxF& boxes,
    std::vector<std::map<std::string, VecFloat>>& Gvalues) {
  Gvalues.clear();

  std::vector<sm_image> im_srcs;
  for (const auto& box : boxes) {
    im_srcs.push_back(shallow_crop_sm_image(im_src, box.rect<int>()));
  }

  method_->Predict(im_srcs, &Gvalues);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<sm_image>& im_srcs,
    std::vector<std::map<std::string, VecFloat>>& Gvalues) {
  Gvalues.clear();

  method_->Predict(im_srcs, &Gvalues);
}
#endif

}  // namespace Algorithm
