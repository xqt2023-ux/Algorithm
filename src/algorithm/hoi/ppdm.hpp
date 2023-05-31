#ifndef SRC_ALGORITHM_HOI_PPDM_HPP_
#define SRC_ALGORITHM_HOI_PPDM_HPP_

#include "module.hpp"

namespace Algorithm {

class HOIPPDM final : public IHoiMethod {
 public:
  HOIPPDM(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

 private:
  void AmendBoxes(const VecSizeI& im_sizes, std::vector<VecRelF>* Grels) const;

  void DecodePPDM(std::vector<const float*> out_datas, const std::vector<VecInt>& out_shapes,
                  VecRelF& rels);

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  VecFloat padding_value_;
  std::vector<std::vector<VecInt>> rel_correct_;
  float threshold_;
  std::string in_str_, in_type_, in_format_;
  VecString out_str_;
  int in_h_, in_w_, top_k_num_, action_num_;
  bool is_bgr_, keep_ratio_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_HOI_PPDM_HPP_
