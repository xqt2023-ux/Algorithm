#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(DetectModule);

DEFINE_DETECT_MODULE_RUN_FUNCTION(const std::vector<cv::Mat> &im_mats,
                                  std::vector<VecBoxF> &Gboxes) {
  method_->Predict(im_mats, &Gboxes);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto &im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto &object : Gboxes[n]) {
      object.xmin = std::max(std::min(object.xmin, im_w - 1.f), 0.f);
      object.ymin = std::max(std::min(object.ymin, im_h - 1.f), 0.f);
      object.xmax = std::max(std::min(object.xmax, im_w - 1.f), 0.f);
      object.ymax = std::max(std::min(object.ymax, im_h - 1.f), 0.f);
    }
  }
}

}  // namespace Algorithm
