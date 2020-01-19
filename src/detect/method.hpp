#ifndef SCOPE_OD_LOCAL_METHOD_HPP
#define SCOPE_OD_LOCAL_METHOD_HPP

#include "common/log.hpp"
#include "common/type.hpp"
#include "common/util.hpp"
#include "common/helper.hpp"
#include "core/network.hpp"
#include "proto/tron.pb.h"

#if defined(USE_OpenCV)
#include "opencv2/opencv.hpp"
#endif

namespace Algorithm {

class LocalMethod {
 public:
  LocalMethod() = default;
  virtual ~LocalMethod() = default;

  virtual void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) = 0;

  virtual void Predict(const cv::Mat &img,std::vector<Object> &pos) = 0;

  virtual void Predict(const cv::Mat &img,std::vector<cv::Rect> &rect,
            std::vector<std::vector<Object>> &pos) = 0;

  virtual void Predict(const std::vector<cv::Mat> &im_mats,
          std::vector<std::vector<Object>> &pos) =0;

};

}  // namespace Algorithm

#endif  // SCOPE_OD_LOCAL_METHOD_HPP
