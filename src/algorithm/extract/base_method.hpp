#ifndef SRC_ALGORITHM_EXTRACT_BASE_METHOD_HPP
#define SRC_ALGORITHM_EXTRACT_BASE_METHOD_HPP

#include "common/helper.hpp"

#include "core/network.hpp"

namespace Algorithm {

class ExtractMethod {
 public:
  ExtractMethod() = default;
  virtual ~ExtractMethod() = default;

  virtual void Setup(const tron::MetaNetParam &meta_net_param,
                     const Shadow::ArgumentHelper &arguments) = 0;

  virtual void Predict(
      const std::vector<cv::Mat> &im_mats,
      std::vector<std::map<std::string, VecFloat>> *Gvalues) = 0;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_BASE_METHOD_HPP
