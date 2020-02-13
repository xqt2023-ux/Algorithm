#include "algorithm.hpp"

#include "detect/ssd.hpp"
#include "detect/yolo.hpp"

#include "common/log.hpp"

namespace Algorithm {

Detect::Detect(const tron::MetaNetParam &meta_net_param,
               const Argument &arguments) {
  const auto &method = meta_net_param.model_info().method();
  if (method == "ssd" || method == "refinedet") {
    method_ = std::make_shared<DetectSSD>();
  } else if (method == "yolo") {
    method_ = std::make_shared<DetectYOLO>();
  } else {
    LOG(FATAL) << "Unknown method " << method;
  }
  method_->Setup(meta_net_param,
                 Shadow::ArgumentHelper(arguments.GetArguments()));
}

void Detect::Predict(const std::vector<cv::Mat> &im_mats,
                     std::vector<VecBoxF> *Gboxes) {
  method_->Predict(im_mats, Gboxes);

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto &im_mat = im_mats[n];
    int im_h = im_mat.rows, im_w = im_mat.cols;
    for (auto &object : Gboxes->at(n)) {
      object.xmin = std::max(std::min(object.xmin, im_w - 1.f), 0.f);
      object.ymin = std::max(std::min(object.ymin, im_h - 1.f), 0.f);
      object.xmax = std::max(std::min(object.xmax, im_w - 1.f), 0.f);
      object.ymax = std::max(std::min(object.ymax, im_h - 1.f), 0.f);
    }
  }
}

}  // namespace Algorithm
