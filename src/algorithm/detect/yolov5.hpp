//
// Created by yankai on 2020/9/28.
//

#ifndef SRC_ALGORITHM_DETECT_YOLOV5_HPP_
#define SRC_ALGORITHM_DETECT_YOLOV5_HPP_

#include "module.hpp"

namespace Algorithm {

class DetectYOLOV5 final : public IDetectMethod {
 public:
  DetectYOLOV5(const tron::MetaNetParam& meta_net_param,
               const Argument& argument);
  ~DetectYOLOV5() override {
    if (device_data_ != nullptr) {
      allocator_->free(device_data_);
    }
  }

  std::vector<VecInt> GetNetworkInputShapes() const override {
    return {in_shape_};
  }

  void Predict(const std::vector<cv::Mat>& im_mats,
               std::vector<VecBoxF>* Gboxes) override;

  void Predict(const std::vector<cv::Mat>& im_mats,
               const std::vector<void*>& im_data,
               std::vector<VecBoxF>* Gboxes) override;

 private:
  void Process(const std::map<std::string, void*>& data_map,
               const std::map<std::string, VecInt>& shape_map,
               std::vector<VecBoxF>* Gboxes);

  void ConvertDetections(float* data, const float* biases, const int num_km_,
                         int out_h, int out_w, VecBoxF* boxes);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  VecFloat threshold_;
  std::string in_str_;
  VecString out_str_;
  VecInt masks_;
  VecFloat anchors_, padding_value_;
  int in_num_, in_c_, in_h_, in_w_, num_classes_, version_;
  float nms_threshold_;
  bool is_bgr_, keep_ratio_;

  void* device_data_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_YOLOV5_HPP_
