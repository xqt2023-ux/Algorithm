#ifndef SRC_ALGORITHM_YOLO_PELEE_HPP
#define SRC_ALGORITHM_YOLO_PELEE_HPP

#include "module.hpp"

namespace Algorithm {

class DetectYOLOPelee final : public IDetectMethod {
 public:
  DetectYOLOPelee(const tron::MetaNetParam &meta_net_param,
                  const Shadow::ArgumentHelper &arguments);
  ~DetectYOLOPelee() override {
    if (device_data_ != nullptr) {
#if defined(USE_CUDA)
      GPUAllocator::ReleaseBuffer<float>(device_data_);
#else
      CPUAllocator::ReleaseBuffer<float>(device_data_);
#endif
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

  void ConvertDetections(float *data, const float *biases, const int num_km_,
                         int out_h, int out_w, VecBoxF *boxes);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  VecFloat biases_, threshold_;
  std::string in_str_;
  VecString out_str_;
  VecInt masks_;
  VecFloat anchors_;
  int in_num_, in_c_, in_h_, in_w_;
  int num_classes_, num_km_, version_;
  float nms_threshold_;

  void *device_data_ = nullptr;
};

class YOLOPeleePipeLine : public IPipeLine {
 public:
  YOLOPeleePipeLine(int channel, int height, int width, int flag = 1,
                    bool resize_with_ratio = false, bool transpose = false) {
    channel_ = channel;
    height_ = height;
    width_ = width;
    flag_ = flag;
    resize_with_ratio_ = resize_with_ratio;
    transpose_ = transpose;
  }

  std::string Name() const override { return "YOLOPeleePipeLine"; };

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void *> &inputs,
           std::vector<void *> &outputs) override;

 private:
  int channel_, height_, width_, flag_;
  bool resize_with_ratio_, transpose_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_YOLO_PELEE_HPP
