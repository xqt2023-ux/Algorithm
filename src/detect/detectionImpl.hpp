#ifndef SCOPE_OD_OD_HPP
#define SCOPE_OD_OD_HPP

#include <memory>
#include "common/type.hpp"
#include "opencv2/opencv.hpp"
#include "proto/tron.pb.h"
#include "common/type.hpp"

namespace Algorithm {


class DetectionImpl {
 public:
  DetectionImpl(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const std::vector<cv::Mat> &im_mat, std::vector<std::vector<Object>> &pos);

  void Predict(const cv::Mat &img,std::vector<Object> &pos);
  
  void Predict(const cv::Mat &img,std::vector<cv::Rect> &rois,std::vector<std::vector<Object>> &pos);

  void SetConfidenceThreshold(float confidence_threshold);

 private:
  std::shared_ptr<void> engine_ = nullptr;


};

}  // namespace Algorithm

#endif  // SCOPE_OD_OD_HPP
