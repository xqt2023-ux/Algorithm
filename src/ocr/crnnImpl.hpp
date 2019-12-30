#ifndef SRC_ALGORITHM_OCR_CRNN_HPP
#define SRC_ALGORITHM_OCR_CRNN_HPP

#include "common/boxes.hpp"
#include "common/type.hpp"

#include "core/network.hpp"

#include <opencv2/opencv.hpp>

namespace Algorithm {

namespace OCR {

class CRNNImpl {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const std::vector<cv::Mat> &im_mats, VecString *contents,
               std::vector<VecFloat> *scores);

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               VecString *contents, std::vector<VecFloat> *scores);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  VecString keys_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace OCR

}  // namespace TAD

#endif  // SRC_ALGORITHM_OCR_CRNN_HPP
