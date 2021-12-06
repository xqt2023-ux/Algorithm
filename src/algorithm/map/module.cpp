#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(MapModule);

DEFINE_MAP_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                               std::vector<cv::Mat>& maps) {
  maps.clear();

  std::vector<cv::Mat> im_mats;
  for (const auto& box : boxes) {
    const auto& rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  method_->Predict(im_mats, &maps);
}

DEFINE_MAP_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                               std::vector<cv::Mat>& maps) {
  maps.clear();

  method_->Predict(im_mats, &maps);
}

DEFINE_MAP_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_mats, callback_func);
}

}  // namespace Algorithm
