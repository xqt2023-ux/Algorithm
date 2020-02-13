#ifndef SRC_ALGORITHM_DETECT_SSD_HPP
#define SRC_ALGORITHM_DETECT_SSD_HPP

#include "base_method.hpp"

namespace Algorithm {

class DetectSSD final : public DetectMethod {
 public:
  DetectSSD() = default;

  void Setup(const tron::MetaNetParam &meta_net_param,
             const Shadow::ArgumentHelper &arguments) override;

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<VecBoxF> *Gboxes) override;

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<VecBoxF> *Gboxes);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::set<int> selected_labels_;
  std::string in_str_, out_str_;
  int max_batch_size_, in_num_, in_c_, in_h_, in_w_, background_label_id_;
  float threshold_, nms_threshold_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_SSD_HPP
