#ifndef SRC_ALGORITHM_DETECT_HPP
#define SRC_ALGORITHM_DETECT_HPP

#include "common/type.hpp"

#include "proto/tron.pb.h"

#include <opencv2/opencv.hpp>

#include <memory>

namespace Algorithm {

class DetectMethod;

class Detect {
 public:
  Detect(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<VecBoxF> *Gboxes);

 private:
  std::shared_ptr<DetectMethod> method_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_HPP
