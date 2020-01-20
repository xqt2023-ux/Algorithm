#ifndef SRC_ALGORITHM_EXTRACT_HPP
#define SRC_ALGORITHM_EXTRACT_HPP

#include "common/type.hpp"

#include "proto/tron.pb.h"

#include <opencv2/opencv.hpp>

#include <memory>

namespace Algorithm {

class ExtractMethod;

class Extract {
 public:
  Extract(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
               std::vector<std::map<std::string, VecFloat>> *Gvalues);

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<std::map<std::string, VecFloat>> *Gvalues);

 private:
  std::shared_ptr<ExtractMethod> method_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_HPP
