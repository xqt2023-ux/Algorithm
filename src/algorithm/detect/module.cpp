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
      object.xmin = Util::constrain(0.f, im_w - 1.f, object.xmin);
      object.ymin = Util::constrain(0.f, im_h - 1.f, object.ymin);
      object.xmax = Util::constrain(0.f, im_w - 1.f, object.xmax);
      object.ymax = Util::constrain(0.f, im_h - 1.f, object.ymax);
    }
  }
}

DEFINE_DETECT_MODULE_RUN_FUNCTION(const std::vector<cv::Mat> &im_mats,
                                  const std::vector<void *> &im_data,
                                  std::vector<VecBoxF> &Gboxes) {
  method_->Predict(im_mats, im_data, &Gboxes);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto &im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto &object : Gboxes[n]) {
      object.xmin = Util::constrain(0.f, im_w - 1.f, object.xmin);
      object.ymin = Util::constrain(0.f, im_h - 1.f, object.ymin);
      object.xmax = Util::constrain(0.f, im_w - 1.f, object.xmax);
      object.ymax = Util::constrain(0.f, im_h - 1.f, object.ymax);
    }
  }
}

}  // namespace Algorithm
