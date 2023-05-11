#ifndef SRC_ALGORITHM_EXTRACT_FEATURE_HPP_
#define SRC_ALGORITHM_EXTRACT_FEATURE_HPP_

#include "module.hpp"

namespace Algorithm {

class ExtractFeature final : public IExtractMethod {
 public:
  ExtractFeature(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

  void Predict(const std::vector<cv::Mat>& im_mats,
               std::vector<std::map<std::string, VecFloat>>* Gvalues,
               std::vector<std::map<std::string, VecInt>>* Gshapes) override;

#if defined(USE_SMCV)
  void Predict(const std::vector<sm_image>& im_src,
               std::vector<std::map<std::string, VecFloat>>* Gvalues,
               std::vector<std::map<std::string, VecInt>>* Gshapes) override;
#endif

 private:
  void Process(const std::map<std::string, void*>& data_map,
               const std::map<std::string, VecInt>& shape_map,
               std::vector<std::map<std::string, VecFloat>>* Gvalues,
               std::vector<std::map<std::string, VecInt>>* Gshapes);

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  VecString categories_;
  std::string in_str_, in_type_, in_format_;
  VecString out_str_;
  int in_c_, in_h_, in_w_, num_data_;
  bool is_bgr_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_FEATURE_HPP_
