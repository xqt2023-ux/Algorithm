#ifndef SRC_ALGORITHM_OCR_BASE_METHOD_HPP
#define SRC_ALGORITHM_OCR_BASE_METHOD_HPP

#include "common/helper.hpp"

#include "core/network.hpp"

namespace Algorithm {

struct OCRObject {
  std::string content;
  VecFloat scores;
};

class OCRMethod {
 public:
  OCRMethod() = default;
  virtual ~OCRMethod() = default;

  virtual void Setup(const tron::MetaNetParam &meta_net_param,
                     const Shadow::ArgumentHelper &arguments) = 0;

  virtual void Predict(const std::vector<cv::Mat> &im_mats,
                       std::vector<OCRObject> *objects) = 0;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_BASE_METHOD_HPP
