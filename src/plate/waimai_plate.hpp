#ifndef SRC_ALGORITHM_PLATE_WAIMAI_PLATE_HPP
#define SRC_ALGORITHM_PLATE_WAIMAI_PLATE_HPP

#include "detect/east.hpp"
#include "ocr/crnn.h"

namespace Algorithm {

namespace Plate {

class WaiMaiPlate {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

 private:
  const cv::RotatedRect Points2RotatedRect(const VecPointF &points);

  const cv::Rect SafeRect(const cv::Mat &src, const cv::RotatedRect &src_rect);

  const cv::Mat AffineCorrect(const cv::Mat &im_mat, const VecPointF &points,
                              int dst_h, int dst_w);
  void AssignArray(Object &boxes,VecBoxF &res);

  Detect::EAST east_;
  OCR::CRNN crnn_;
};

}  // namespace Plate

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PLATE_WAIMAI_PLATE_HPP
