#include "detectionImpl.hpp"

#include "detect_ssd.hpp"

#include "east.hpp"
#include "common/type.hpp"

namespace Algorithm {

  DetectionImpl::DetectionImpl(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  const auto &method = meta_net_param.model_info().method();
  if (method == "refinedet" || method == "ssd") {
    engine_ = std::make_shared<Algorithm::DetectSSD>();
      std::cout<<"Load SSD Model";
  }
  else {
    engine_ = std::make_shared<Algorithm::Detect::EAST>();
    std::cout<<"Load East Model";
//    Algorithm::LOG(FATAL) << "Unknown method " << method;
  }
  auto *engine = reinterpret_cast<Algorithm::LocalMethod *>(engine_.get());
  engine->Setup(meta_net_param, gpu_id);
}


void DetectionImpl::Predict(const std::vector<cv::Mat> &im_mat, std::vector<std::vector<Algorithm::Object>> &pos) {
    auto *engine = reinterpret_cast<Algorithm::LocalMethod *>(engine_.get());
    engine->Predict(im_mat,pos);
}

void DetectionImpl::SetConfidenceThreshold(float confidence_threshold) {
  auto *engine = reinterpret_cast<Algorithm::LocalMethod *>(engine_.get());
  if (typeid(*engine) == typeid(Algorithm::DetectSSD)) {
    auto ptr = reinterpret_cast<Algorithm::DetectSSD *>(engine);
    ptr->SetConfidenceThreshold(confidence_threshold);
  }
}

    void DetectionImpl::Predict(const cv::Mat &img, std::vector<Object> &pos) {
        auto *engine = reinterpret_cast<Algorithm::LocalMethod *>(engine_.get());
        engine->Predict(img,pos);
    }

    void DetectionImpl::Predict(const cv::Mat &img, std::vector<cv::Rect> &rois, std::vector<std::vector<Object>> &pos) {
        auto *engine = reinterpret_cast<Algorithm::LocalMethod *>(engine_.get());

        engine->Predict(img,rois,pos);

    }


}  // namespace Algorithm
