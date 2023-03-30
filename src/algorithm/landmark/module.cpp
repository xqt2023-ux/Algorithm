#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(LandmarkModule);

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                                    std::vector<VecPolygonF>& Gpolygons) {
  Gpolygons.clear();

  std::vector<cv::Mat> im_mats;
  for (const auto& box : boxes) {
    const auto& rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  method_->Predict(im_mats, &Gpolygons);

  for (int n = 0; n < boxes.size(); ++n) {
    const auto& box = boxes[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& polygon : Gpolygons[n]) {
      for (auto& point : polygon.points) {
        point.x = Util::constrain(0.f, im_w - 1.f, point.x + box.xmin);
        point.y = Util::constrain(0.f, im_h - 1.f, point.y + box.ymin);
      }
    }
  }
}

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                                    std::vector<VecPolygonF>& Gpolygons) {
  Gpolygons.clear();

  method_->Predict(im_mats, &Gpolygons);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto& polygon : Gpolygons[n]) {
      for (auto& point : polygon.points) {
        point.x = Util::constrain(0.f, im_w - 1.f, point.x);
        point.y = Util::constrain(0.f, im_h - 1.f, point.y);
      }
    }
  }
}

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>& im_mats,
                                    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_mats, callback_func);
}

#if defined(USE_SMCV)
DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const sm_image& im_src, const VecBoxF& boxes,
                                    std::vector<VecPolygonF>& Gpolygons) {
  Gpolygons.clear();

  std::vector<sm_image> im_srcs;
  for (const auto& box : boxes) {
    im_srcs.push_back(shallow_crop_sm_image(im_src, box.rect<int>()));
  }

  method_->Predict(im_srcs, &Gpolygons);

  for (int n = 0; n < boxes.size(); ++n) {
    const auto& box = boxes[n];
    int im_h = im_src.height, im_w = im_src.width;
    for (auto& polygon : Gpolygons[n]) {
      for (auto& point : polygon.points) {
        point.x = Util::constrain(0.f, im_w - 1.f, point.x + box.xmin);
        point.y = Util::constrain(0.f, im_h - 1.f, point.y + box.ymin);
      }
    }
  }
}

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                                    std::vector<VecPolygonF>& Gpolygons) {
  Gpolygons.clear();

  method_->Predict(im_srcs, &Gpolygons);

  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    int im_h = im_src.height, im_w = im_src.width;
    for (auto& polygon : Gpolygons[n]) {
      for (auto& point : polygon.points) {
        point.x = Util::constrain(0.f, im_w - 1.f, point.x);
        point.y = Util::constrain(0.f, im_h - 1.f, point.y);
      }
    }
  }
}

DEFINE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>& im_srcs,
                                    const CallbackFunc& callback_func) {
  method_->PredictAsync(im_srcs, callback_func);
}
#endif

}  // namespace Algorithm
