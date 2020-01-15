#ifndef SRC_ALGORITHM_DETECT_EAST_HPP
#define SRC_ALGORITHM_DETECT_EAST_HPP

#include "common/type.hpp"

#include "core/network.hpp"

#include <opencv2/opencv.hpp>

#include "method.hpp"

namespace Algorithm {

namespace Detect {

class EAST: public LocalMethod{
 public:
   void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) override ;

   void Predict(const cv::Mat &im_mat,
             std::vector<Object> &pos) override;

   void Predict(const std::vector<cv::Mat> &im_mats,
                 std::vector<std::vector<Object>> &pos) override ;

   void Predict(const cv::Mat &img,std::vector<cv::Rect> &rois,std::vector<std::vector<Object>> &pos) override;


 private:
  void Process(const std::vector<float> &in_data, const std::vector<int> &in_shape, int offset,
                std::vector<std::vector<Quad>> &quad);

  Shadow::Network net_;
  std::vector<float> in_data_;
  std::vector<int> in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace Detect

}  // namespace TAD

#endif  // SRC_ALGORITHM_DETECT_EAST_HPP
