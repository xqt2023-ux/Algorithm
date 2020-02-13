#ifndef SRC_ALGORITHM_DETECT_YOLO_HPP
#define SRC_ALGORITHM_DETECT_YOLO_HPP

#include "base_method.hpp"

namespace Algorithm {

class DetectYOLO final : public DetectMethod {
 public:
  DetectYOLO() = default;

  void Setup(const tron::MetaNetParam &meta_net_param,
             const Shadow::ArgumentHelper &arguments) override;

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<VecBoxF> *Gboxes) override;

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<VecBoxF> *Gboxes);

  void ConvertDetections(float *data, const float *biases, int out_h, int out_w,
                         VecBoxF *boxes);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  VecFloat biases_;
  std::string in_str_;
  VecString out_str_;
  int max_batch_size_, in_num_, in_c_, in_h_, in_w_;
  int num_classes_, num_km_, version_;
  float threshold_, nms_threshold_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_YOLO_HPP
