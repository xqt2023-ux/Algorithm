#ifndef SRC_ALGORITHM_LANDMARK_EAST_HPP_
#define SRC_ALGORITHM_LANDMARK_EAST_HPP_

#include "module.hpp"

namespace Algorithm {

class LandmarkEAST final : public ILandmarkMethod {
 public:
  LandmarkEAST(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

  void Predict(const std::vector<cv::Mat>& im_mats, std::vector<VecPolygonF>* Gpolygons) override;

#if defined(USE_SMCV)
  void Predict(const std::vector<sm_image>& im_srcs, std::vector<VecPolygonF>* Gpolygons) override;
#endif

 private:
  void Process(const std::map<std::string, void*>& data_map,
               const std::map<std::string, VecInt>& shape_map, std::vector<VecPolygonF>* Bpolygons);

  void AmendPolygons(const VecSizeI& im_sizes, std::vector<VecPolygonF>* Gpolygons) const;

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  std::string in_str_, in_type_, in_format_, out_str_;
  int in_c_, in_h_, in_w_, num_data_, left_alignment_;
  bool is_bgr_, keep_ratio_, align_center_, use_keypoint_;
  float box_threshold_, mean_threshold_;
  std::vector<float> heatmap_peak_threshold_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_EAST_HPP_
