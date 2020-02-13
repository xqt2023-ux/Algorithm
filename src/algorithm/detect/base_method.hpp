#ifndef SRC_ALGORITHM_DETECT_BASE_METHOD_HPP
#define SRC_ALGORITHM_DETECT_BASE_METHOD_HPP

#include "common/helper.hpp"

#include "core/network.hpp"

namespace Algorithm {

class DetectMethod {
 public:
  DetectMethod() = default;
  virtual ~DetectMethod() = default;

  virtual void Setup(const tron::MetaNetParam &meta_net_param,
                     const Shadow::ArgumentHelper &arguments) = 0;

  virtual void Predict(const std::vector<cv::Mat> &im_mats,
                       std::vector<VecBoxF> *Gboxes) = 0;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_DETECT_BASE_METHOD_HPP
