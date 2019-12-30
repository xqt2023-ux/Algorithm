#ifndef SRC_ALGORITHM_OCR_CLASSIFY_HPP
#define SRC_ALGORITHM_OCR_CLASSIFY_HPP

#include "common/boxes.hpp"
#include "common/type.hpp"

#include "core/network.hpp"

#include <opencv2/opencv.hpp>

namespace Algorithm {

namespace OCR {

class ClassifyImpl {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const std::vector<cv::Mat> &im_mats, std::vector<int> *types);

  void Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::vector<float>> &types);

  void Process(const VecFloat &in_data, const VecInt &in_shape,VecInt *types);

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape, std::vector<std::vector<float >> &types);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace OCR

}  // namespace TAD

#endif  // SRC_ALGORITHM_OCR_CLASSIFY_HPP
