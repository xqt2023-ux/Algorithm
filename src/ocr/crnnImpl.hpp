#ifndef SRC_ALGORITHM_OCR_CRNN_HPP
#define SRC_ALGORITHM_OCR_CRNN_HPP

#include "common/type.hpp"

#include "core/network.hpp"

#include <opencv2/opencv.hpp>

namespace Algorithm {

namespace OCR {

class CRNNImpl {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::string> &contents,
               std::vector<std::vector<float>> &scores);

  void Predict(const cv::Mat &im_mats, std::string &contents,std::vector<float> &scores);

  void Predict(const cv::Mat &img,std::vector<cv::Rect> &rois,std::vector<std::string> &contents,std::vector<std::vector<float>> &scores);

 private:
  void Process(const std::vector<float> &in_data, const std::vector<int> &in_shape,
               std::vector<std::string> &contents, std::vector<std::vector<float>> &scores);

  Shadow::Network net_;
  std::vector<float> in_data_;
  std::vector<int> in_shape_;
  std::string in_str_, out_str_;
  std::vector<std::string> keys_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace OCR

}  // namespace TAD

#endif  // SRC_ALGORITHM_OCR_CRNN_HPP
