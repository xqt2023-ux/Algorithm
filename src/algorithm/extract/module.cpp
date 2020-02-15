#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(ExtractModule);

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const cv::Mat &im_mat, const VecBoxF &boxes,
    std::vector<std::map<std::string, VecFloat>> &Gvalues) {
  std::vector<cv::Mat> im_mats;
  for (const auto &box : boxes) {
    const auto &rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  method_->Predict(im_mats, &Gvalues);
}

DEFINE_EXTRACT_MODULE_RUN_FUNCTION(
    const std::vector<cv::Mat> &im_mats,
    std::vector<std::map<std::string, VecFloat>> &Gvalues) {
  method_->Predict(im_mats, &Gvalues);
}

}  // namespace Algorithm
