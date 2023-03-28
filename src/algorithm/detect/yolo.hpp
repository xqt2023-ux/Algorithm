#ifndef SRC_ALGORITHM_DETECT_YOLO_HPP_
#define SRC_ALGORITHM_DETECT_YOLO_HPP_

#include "module.hpp"

namespace Algorithm {

class DetectYOLO final : public IDetectMethod {
 public:
  DetectYOLO(const tron::MetaNetParam& meta_net_param,
             const Argument& argument);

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

  void ConvertDetections(float* data, const float* biases, int num_km,
                         int out_h, int out_w, VecBoxF* boxes);

  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  std::string in_str_, in_type_;
  VecString out_str_;
  VecInt masks_;
  VecFloat threshold_, anchors_, padding_value_;
  int in_c_, in_h_, in_w_, num_data_, num_classes_, left_alignment_, version_;
  float nms_threshold_;
  bool is_bgr_, keep_ratio_, align_center_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_YOLO_HPP_
