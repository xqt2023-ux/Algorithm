#ifndef SRC_ALGORITHM_DETECT_GENERAL_HPP_
#define SRC_ALGORITHM_DETECT_GENERAL_HPP_

#include "module.hpp"

namespace Algorithm {

class DetectGeneral : public IDetectMethod {
 public:
  DetectGeneral(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

 protected:
  void AmendBoxes(const VecSizeI& im_sizes, std::vector<VecBoxF>* Gboxes) const;

  virtual void CustomAmendBoxes(std::vector<VecBoxF>* Gboxes) const;

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  VecFloat threshold_, padding_value_;
  std::set<int> ignored_labels_;
  std::string in_str_, in_type_, in_format_, out_str_;
  int in_h_, in_w_, num_classes_, left_alignment_;
  float nms_threshold_;
  bool output_max_score_, output_object_score_, output_min_max_box_, output_normalized_box_,
      is_bgr_, keep_ratio_, align_center_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_GENERAL_HPP_
