#ifndef SHADOW_ALGORITHM_DETECT_SSD_HPP
#define SHADOW_ALGORITHM_DETECT_SSD_HPP

#include "method.hpp"
#include "common/helper.hpp"
namespace Algorithm {

class DetectSSD final : public LocalMethod {
 public:
  DetectSSD() = default;

  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) override;

  void SetConfidenceThreshold(float confidence_threshold);

  void Predict(const std::vector<cv::Mat> &im_mats,std::vector<std::vector<Object>> &pos) override ;
  
  void Predict(const cv::Mat &img,std::vector<Object> &pos) override;
  
  void Predict(const cv::Mat &img,std::vector<cv::Rect> &rect,std::vector<std::vector<Object>> &pos) override;

private:

  void Process(const std::vector<float> &in_data, const std::vector<int> &in_shape,
               std::vector<std::vector<Boxes>> &Gboxes, Profiler *profiler);

  Shadow::Network net_;
  std::vector<float> in_data_;
  std::vector<int> in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_, background_label_id_;
  float threshold_, nms_threshold_;
};

}  // namespace Algorithm

#endif  // SHADOW_ALGORITHM_DETECT_SSD_HPP
