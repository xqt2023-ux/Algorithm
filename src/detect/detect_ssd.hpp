#ifndef SHADOW_ALGORITHM_DETECT_SSD_HPP
#define SHADOW_ALGORITHM_DETECT_SSD_HPP

#include "method.hpp"

namespace Algorithm {

class DetectSSD final : public LocalMethod {
 public:
  DetectSSD() = default;

  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) override;

  void SetConfidenceThreshold(float confidence_threshold);
  void Predict(const std::vector<cv::Mat> &im_mats,
                 std::vector<std::vector<Object>> *Gpoints) override ;

private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<VecBoxF> *Gboxes, Profiler *profiler);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_, background_label_id_;
  float threshold_, nms_threshold_;
};

}  // namespace Algorithm

#endif  // SHADOW_ALGORITHM_DETECT_SSD_HPP
