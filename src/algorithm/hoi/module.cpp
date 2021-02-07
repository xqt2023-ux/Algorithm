#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(HoiModule);

DEFINE_HOI_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                               std::vector<VecRelF>& Grels) {
  method_->Predict(im_mats, &Grels);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& object : Grels[n]) {
      object.box_sub.xmin =
          Util::constrain(0.f, im_w - 1.f, object.box_sub.xmin);
      object.box_sub.ymin =
          Util::constrain(0.f, im_h - 1.f, object.box_sub.ymin);
      object.box_sub.xmax =
          Util::constrain(0.f, im_w - 1.f, object.box_sub.xmax);
      object.box_sub.ymax =
          Util::constrain(0.f, im_h - 1.f, object.box_sub.ymax);

      object.box_obj.xmin =
          Util::constrain(0.f, im_w - 1.f, object.box_obj.xmin);
      object.box_obj.ymin =
          Util::constrain(0.f, im_h - 1.f, object.box_obj.ymin);
      object.box_obj.xmax =
          Util::constrain(0.f, im_w - 1.f, object.box_obj.xmax);
      object.box_obj.ymax =
          Util::constrain(0.f, im_h - 1.f, object.box_obj.ymax);
    }
  }
}

DEFINE_HOI_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                               const std::vector<void*>& im_data,
                               std::vector<VecRelF>& Grels) {
  method_->Predict(im_mats, im_data, &Grels);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& object : Grels[n]) {
      object.box_sub.xmin =
          Util::constrain(0.f, im_w - 1.f, object.box_sub.xmin);
      object.box_sub.ymin =
          Util::constrain(0.f, im_h - 1.f, object.box_sub.ymin);
      object.box_sub.xmax =
          Util::constrain(0.f, im_w - 1.f, object.box_sub.xmax);
      object.box_sub.ymax =
          Util::constrain(0.f, im_h - 1.f, object.box_sub.ymax);

      object.box_obj.xmin =
          Util::constrain(0.f, im_w - 1.f, object.box_obj.xmin);
      object.box_obj.ymin =
          Util::constrain(0.f, im_h - 1.f, object.box_obj.ymin);
      object.box_obj.xmax =
          Util::constrain(0.f, im_w - 1.f, object.box_obj.xmax);
      object.box_obj.ymax =
          Util::constrain(0.f, im_h - 1.f, object.box_obj.ymax);
    }
  }
}

}  // namespace Algorithm
