#ifndef SRC_ALGORITHM_DETECT_SSD_HPP_
#define SRC_ALGORITHM_DETECT_SSD_HPP_

#include "module.hpp"

namespace Algorithm {

class DetectSSD final : public IDetectMethod {
 public:
  DetectSSD(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override {
    return {in_shape_};
  }

  void Predict(const std::vector<cv::Mat>& im_mats,
               std::vector<VecBoxF>* Gboxes) override;

  void Predict(const std::vector<cv::Mat>& im_mats,
               const std::vector<void*>& im_data,
               std::vector<VecBoxF>* Gboxes) override;

#if defined(USE_SMCV)
  void Predict(const std::vector<sm_image>& im_srcs,
               std::vector<VecBoxF>* Gboxes) override;
#endif

 private:
  void Process(const std::map<std::string, void*>& data_map,
               const std::map<std::string, VecInt>& shape_map,
               std::vector<VecBoxF>* Bboxes);

  void AmendBoxes(const VecSizeI& im_sizes, std::vector<VecBoxF>* Gboxes) const;

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  VecFloat threshold_, padding_value_;
  std::set<int> selected_labels_;
  std::string in_str_, in_type_, out_str_;
  int in_c_, in_h_, in_w_, num_data_, num_classes_, background_label_id_,
      left_alignment_;
  float nms_threshold_;
  bool output_max_score_, output_normalized_box_, is_bgr_, keep_ratio_,
      align_center_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_SSD_HPP_
