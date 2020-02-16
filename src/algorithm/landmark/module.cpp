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
        point.x = std::max(std::min(point.x + box.xmin, im_w - 1.f), 0.f);
        point.y = std::max(std::min(point.y + box.ymin, im_h - 1.f), 0.f);
      }
    }
  }
}

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<cv::Mat> &im_mats,
                                    std::vector<VecPolygonF> &Gpolygons) {
  method_->Predict(im_mats, &Gpolygons);
}

}  // namespace Algorithm
