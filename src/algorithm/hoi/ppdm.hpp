#ifndef SRC_ALGORITHM_HOI_PPDM_HPP_
#define SRC_ALGORITHM_HOI_PPDM_HPP_

#include "module.hpp"

namespace Algorithm {

class HOIPPDM final : public IHoiMethod {
 public:
  HOIPPDM(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override {
    return {in_shape_};
  }

  void Predict(const std::vector<cv::Mat>& im_mats,
               std::vector<VecRelF>* Grels) override;

  void Predict(const std::vector<cv::Mat>& im_mats,
               const std::vector<void*>& im_data,
               std::vector<VecRelF>* Grels) override;

 private:
  void Process(const std::map<std::string, void*>& data_map,
               const std::map<std::string, VecInt>& shape_map,
               std::vector<VecRelF>* Grels);

  void AmendBoxes(const VecSizeI& im_sizes, std::vector<VecRelF>* Grels) const;

  void DecodePPDM(std::vector<const float*> out_datas,
                  const std::vector<VecInt>& out_shapes, VecRelF& rels);

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  VecFloat padding_value_;
  std::vector<std::vector<VecInt>> rel_correct_;
  float threshold_;
  std::string in_str_, in_type_;
  VecString out_str_;
  int in_c_, in_h_, in_w_, num_data_, top_k_num_, action_num_;
  bool is_bgr_, keep_ratio_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_HOI_PPDM_HPP_
