#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(HoiModule);

DEFINE_HOI_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                               std::vector<VecRelF>& Grels) {
  Grels.clear();

  method_->Predict(im_mats, &Grels);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& object : Grels[n]) {
      Helper::Clip(object.box_sub, &object.box_sub, 0.f, 0.f, im_w - 1.f,
                   im_h - 1.f);
      Helper::Clip(object.box_obj, &object.box_obj, 0.f, 0.f, im_w - 1.f,
                   im_h - 1.f);
    }
  }
}

DEFINE_HOI_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                               const std::vector<void*>& im_data,
                               std::vector<VecRelF>& Grels) {
  Grels.clear();

  CHECK_EQ(im_mats.size(), im_data.size());

  method_->Predict(im_mats, im_data, &Grels);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& object : Grels[n]) {
      Helper::Clip(object.box_sub, &object.box_sub, 0.f, 0.f, im_w - 1.f,
                   im_h - 1.f);
      Helper::Clip(object.box_obj, &object.box_obj, 0.f, 0.f, im_w - 1.f,
                   im_h - 1.f);
    }
  }
}

DEFINE_HOI_MODULE_RUN_FUNCTION(
    const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_mats, callback_func);
}

}  // namespace Algorithm
