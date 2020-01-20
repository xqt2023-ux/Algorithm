#include "algorithm.hpp"

#include "common/log.hpp"

namespace Algorithm {

cv::Mat PerspectiveAlignment(const cv::Mat &im_mat,
                             const std::vector<cv::Point2f> &points, int dst_h,
                             int dst_w) {
  CHECK_EQ(points.size(), 4);

  std::vector<cv::Point2f> dst_points{{0, 0},
                                      {float(dst_w), 0},
                                      {float(dst_w), float(dst_h)},
                                      {0, float(dst_h)}};

  const auto &transform = cv::getPerspectiveTransform(points, dst_points);

  cv::Mat aligned_mat;
  cv::warpPerspective(im_mat, aligned_mat, transform, cv::Size(dst_w, dst_h));

  return aligned_mat;
}

}  // namespace Algorithm
