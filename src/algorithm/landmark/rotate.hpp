#ifndef SRC_ALGORITHM_LANDMARK_ROTATE_HPP_
#define SRC_ALGORITHM_LANDMARK_ROTATE_HPP_

#include "module.hpp"

namespace Algorithm {

class LandmarkROTATE final : public ILandmarkMethod {
 public:
  LandmarkROTATE(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

 private:
  void AmendPolygons(const VecSizeI& im_sizes, std::vector<VecPolygonF>* Gpolygons) const;

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  VecFloat threshold_, padding_value_;
  std::string in_str_, in_type_, in_format_, out_str_;
  int in_h_, in_w_, left_alignment_, num_classes_, omega_, angle_range_, angle_offset_;
  bool is_bgr_, keep_ratio_, align_center_;
  float nms_threshold_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_ROTATE_HPP_
