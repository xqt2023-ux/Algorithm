#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(LandmarkModule);

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const cv::Mat &im_mat, const VecBoxF &boxes,
                                    std::vector<VecPolygonF> &Gpolygons) {
  std::vector<cv::Mat> im_mats;
  for (const auto &box : boxes) {
    const auto &rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  method_->Predict(im_mats, &Gpolygons);

  for (int n = 0; n < boxes.size(); ++n) {
    const auto &box = boxes[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto &polygon : Gpolygons[n]) {
      for (auto &point : polygon.points) {
        point.x = Util::constrain(0.f, im_w - 1.f, point.x + box.xmin);
        point.y = Util::constrain(0.f, im_h - 1.f, point.y + box.ymin);
      }
    }
  }
}

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<cv::Mat> &im_mats,
                                    std::vector<VecPolygonF> &Gpolygons) {
  method_->Predict(im_mats, &Gpolygons);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto &im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto &polygon : Gpolygons[n]) {
      for (auto &point : polygon.points) {
        point.x = Util::constrain(0.f, im_w - 1.f, point.x);
        point.y = Util::constrain(0.f, im_h - 1.f, point.y);
      }
    }
  }
}

}  // namespace Algorithm
