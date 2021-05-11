#ifndef SRC_ALGORITHM_DETECT_YOLOV3_HPP_
#define SRC_ALGORITHM_DETECT_YOLOV3_HPP_

#include "module.hpp"

namespace Algorithm {

class DetectYOLOV3 final : public IDetectMethod {
 public:
  DetectYOLOV3(const tron::MetaNetParam& meta_net_param,
               const Argument& argument);

  std::vector<VecInt> GetNetworkInputShapes() const override {
    return {in_shape_};
  }

  void Predict(const std::vector<cv::Mat>& im_mats,
               std::vector<VecBoxF>* Gboxes) override;

  void Predict(const std::vector<cv::Mat>& im_mats,
               const std::vector<void*>& im_data,
               std::vector<VecBoxF>* Gboxes) override;

  void Predict(const std::vector<sm_image>& im_srcs,
               std::vector<VecBoxF>* Gboxes) override;

 private:
  void Process(const std::map<std::string, void*>& data_map,
               const std::map<std::string, VecInt>& shape_map,
               std::vector<VecBoxF>* Gboxes);

  void AmendBoxes(const std::vector<cv::Mat>& im_mats,
                  std::vector<VecBoxF>* Gboxes) const;

  void AmendBoxes(const std::vector<sm_image>& im_srcs,
                  std::vector<VecBoxF>* Gboxes) const;

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  VecFloat threshold_, padding_value_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_, num_classes_;
  float nms_threshold_;
  bool output_max_score_, is_bgr_, keep_ratio_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_YOLOV3_HPP_
