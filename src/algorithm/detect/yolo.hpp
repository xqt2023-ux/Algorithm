#ifndef SRC_ALGORITHM_DETECT_YOLO_HPP_
#define SRC_ALGORITHM_DETECT_YOLO_HPP_

#include "module.hpp"

namespace Algorithm {

class DetectYOLO final : public IDetectMethod {
 public:
  DetectYOLO(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

 private:
  void AmendBoxes(const VecSizeI& im_sizes, std::vector<VecBoxF>* Gboxes) const;

  void ConvertDetections(float* data, const float* biases, int num_km, int out_h, int out_w,
                         VecBoxF* boxes);

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  std::string in_str_, in_type_, in_format_;
  VecString out_str_;
  VecInt masks_;
  VecFloat threshold_, anchors_, padding_value_;
  int in_h_, in_w_, num_classes_, left_alignment_, version_;
  float nms_threshold_;
  bool is_bgr_, keep_ratio_, align_center_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_YOLO_HPP_
