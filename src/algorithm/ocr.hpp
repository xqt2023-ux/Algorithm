#ifndef SRC_ALGORITHM_OCR_HPP
#define SRC_ALGORITHM_OCR_HPP

#include "common/type.hpp"

#include "proto/tron.pb.h"

#include <opencv2/opencv.hpp>

#include <memory>

namespace Algorithm {

class OCRMethod;

class OCR {
 public:
  OCR(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
               VecString *Gcontents, std::vector<VecFloat> *Gscores);

  void Predict(const std::vector<cv::Mat> &im_mats, VecString *Gcontents,
               std::vector<VecFloat> *Gscores);

 private:
  std::shared_ptr<OCRMethod> method_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_HPP
