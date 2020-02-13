#include "algorithm.hpp"

#include "extract/feature.hpp"

#include "common/log.hpp"

namespace Algorithm {

Extract::Extract(const tron::MetaNetParam &meta_net_param,
                 const Argument &arguments) {
  const auto &method = meta_net_param.model_info().method();
  if (method == "feature" || method == "classify") {
    method_ = std::make_shared<ExtractFeature>();
  } else {
    LOG(FATAL) << "Unknown method " << method;
  }
  method_->Setup(meta_net_param,
                 Shadow::ArgumentHelper(arguments.GetArguments()));
}

void Extract::Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
                      std::vector<std::map<std::string, VecFloat>> *Gvalues) {
  std::vector<cv::Mat> im_mats;
  for (const auto &box : boxes) {
    const auto &rect = box.RectInt();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }
  method_->Predict(im_mats, Gvalues);
}

void Extract::Predict(const std::vector<cv::Mat> &im_mats,
                      std::vector<std::map<std::string, VecFloat>> *Gvalues) {
  method_->Predict(im_mats, Gvalues);
}

}  // namespace Algorithm
