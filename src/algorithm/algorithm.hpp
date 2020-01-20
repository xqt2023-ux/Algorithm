#ifndef SRC_ALGORITHM_ALGORITHM_HPP
#define SRC_ALGORITHM_ALGORITHM_HPP

#include "common/helper.hpp"

namespace Algorithm {

cv::Mat PerspectiveAlignment(const cv::Mat &im_mat,
                             const std::vector<cv::Point2f> &points, int dst_h,
                             int dst_w);

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_ALGORITHM_HPP
