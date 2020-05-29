#ifndef SRC_ALGORITHM_DETECT_YOLOV3_HPP
#define SRC_ALGORITHM_DETECT_YOLOV3_HPP

#include "module.hpp"

namespace Algorithm {

class DetectYOLOV3 final : public IDetectMethod {
 public:
  DetectYOLOV3(const tron::MetaNetParam &meta_net_param,
               const Shadow::ArgumentHelper &arguments);
  ~DetectYOLOV3() override {
    if (device_data_ != nullptr) {
      allocator_->free(device_data_);
    }
  }

  std::vector<VecInt> GetNetworkInputShapes() const override {
    return {in_shape_};
  }

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<VecBoxF> *Gboxes) override;

  void Predict(const std::vector<cv::Mat> &im_mats,
               const std::vector<void *> &im_data,
               std::vector<VecBoxF> *Gboxes) override;

 private:
  void Process(const std::map<std::string, void *> &data_map,
               const std::map<std::string, VecInt> &shape_map,
               std::vector<VecBoxF> *Gboxes);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  VecFloat threshold_;
  std::string in_str_, out_str_;
  int output_max_score_;
  int in_num_, in_c_, in_h_, in_w_, num_classes_;
  float nms_threshold_;

  void *device_data_ = nullptr;
};

class YOLOV3PipeLine : public IPipeLine {
 public:
  YOLOV3PipeLine(int channel, int height, int width, int flag = 1,
                 bool resize_with_ratio = false, bool transpose = false) {
    channel_ = channel;
    height_ = height;
    width_ = width;
    flag_ = flag;
    resize_with_ratio_ = resize_with_ratio;
    transpose_ = transpose;
  }

  std::string Name() const override { return "YOLOV3PipeLine"; };

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void *> &inputs,
           std::vector<void *> &outputs,
           std::shared_ptr<Profiler> profiler) override;

 private:

  int channel_, height_, width_, flag_;
  bool resize_with_ratio_, transpose_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_YOLOV3_HPP
