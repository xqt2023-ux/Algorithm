#ifndef SRC_ALGORITHM_DETECT_EAST_HPP
#define SRC_ALGORITHM_DETECT_EAST_HPP

#include "common/boxes.hpp"
#include "common/type.hpp"

#include "core/network.hpp"

#include <opencv2/opencv.hpp>

#include "method.hpp"

namespace Algorithm {

namespace Detect {

class EAST: public LocalMethod{
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) override ;

//  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

  void PredictSingle(const cv::Mat &im_mat,
             std::vector<Object> &Gpoints);

    void Predict(const std::vector<cv::Mat> &im_mats,
                 std::vector<std::vector<Object>> *Gpoints) override ;


 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape, int offset,
               VecBoxF *boxes);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace Detect

}  // namespace TAD

#endif  // SRC_ALGORITHM_DETECT_EAST_HPP
