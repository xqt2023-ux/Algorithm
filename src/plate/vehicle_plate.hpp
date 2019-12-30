#ifndef SRC_ALGORITHM_PLATE_VEHICLE_PLATE_HPP
#define SRC_ALGORITHM_PLATE_VEHICLE_PLATE_HPP

#include "detect/east.hpp"
#include "classify/classify.h"
#include "ocr/crnn.h"

namespace Algorithm {

namespace Plate {

class VehiclePlate {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
  void SetFirstCharacterDefaultValue(float min_score, const std::string& default_value) {
    first_character_min_score_      = min_score;
    first_character_default_value_  = default_value;
  }
  void AssignArray(Object &boxes,VecBoxF &res);
  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

 private:
  const cv::RotatedRect Points2RotatedRect(const VecPointF &points);

  const cv::Rect SafeRect(const cv::Mat &src, const cv::RotatedRect &src_rect);

  const cv::Mat AffineCorrect(const cv::Mat &im_mat, const VecPointF &points,
                              int dst_h, int dst_w);

  Detect::EAST east_;
  Algorithm::OCR::Classify classify_;
  Algorithm::OCR::CRNN crnn_single_, crnn_double_;
  float first_character_min_score_ = 0.0f;
  std::string first_character_default_value_;
};

}  // namespace Plate

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PLATE_VEHICLE_PLATE_HPP
