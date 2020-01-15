#ifndef SRC_ALGORITHM_OCR_CLASSIFY_HPP
#define SRC_ALGORITHM_OCR_CLASSIFY_HPP

#include "common/type.hpp"

#include "core/network.hpp"

#include <opencv2/opencv.hpp>

namespace Algorithm {
namespace Classify{
class ClassifyImpl {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
	
  void Predict(const cv::Mat &im_mats, std::vector<float> &types);
  
  void Predict(const cv::Mat &im_mats,const std::vector<cv::Rect> &rois,std::vector<std::vector<float>> & types);
  
  void Predict(const std::vector<cv::Mat> &im_mat,std::vector<std::vector<float>> &types);

 private:
  void Process(const std::vector<float> &in_data, const std::vector<int> &in_shape, std::vector<std::vector<float>> &types);

  Shadow::Network net_;
  std::vector<float> in_data_;
  std::vector<int> in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_;
};
}
}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_CLASSIFY_HPP
