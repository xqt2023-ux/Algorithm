//
// Created by yankai on 2021/1/21.
//

#ifndef SRC_ALGORITHM_HOI_PPDM_HPP_
#define SRC_ALGORITHM_HOI_PPDM_HPP_

#include "module.hpp"

namespace Algorithm {

class HOIPPDM final : public IHoiMethod {
 public:
  HOIPPDM(const tron::MetaNetParam& meta_net_param, const Argument& argument);
  ~HOIPPDM() override {
    if (device_data_ != nullptr) {
      allocator_->free(device_data_);
    }
  }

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

  void DecodePPDM(std::vector<const float*> out_datas,
                  const std::vector<VecInt>& out_shapes, VecRelF& rels);

  Shadow::Network net_;
  VecFloat in_data_, padding_value_;
  VecInt in_shape_;
  std::vector<std::vector<VecInt>> rel_correct_;
  float threshold_;
  std::string in_str_;
  std::vector<std::string> out_str_;
  int in_num_, in_c_, in_h_, in_w_, num_classes_, top_k_num_, action_num_;
  float nms_threshold_;
  bool is_bgr_, keep_ratio_;

  void* device_data_ = nullptr;
};

}  // namespace Algorithm

#endif  // ALGORITHM_SRC_ALGORITHM_HOI_PPDM_HPP_
