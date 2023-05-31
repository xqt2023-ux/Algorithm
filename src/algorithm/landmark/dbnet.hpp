#ifndef SRC_ALGORITHM_LANDMARK_DBNET_HPP_
#define SRC_ALGORITHM_LANDMARK_DBNET_HPP_

#include "module.hpp"

namespace Algorithm {

class LandmarkDBNET final : public ILandmarkMethod {
 public:
  LandmarkDBNET(const tron::MetaNetParam& meta_net_param, const Argument& argument);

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
  VecFloat padding_value_;
  std::string in_str_, in_type_, in_format_, out_str_;
  int in_h_, in_w_, min_size_, left_alignment_;
  bool is_bgr_, keep_ratio_, align_center_;
  float box_threshold_, pixel_threshold_, unclip_ratio_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_DBNET_HPP_
