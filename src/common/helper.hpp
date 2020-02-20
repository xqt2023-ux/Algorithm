#ifndef SRC_COMMON_HELPER_HPP
#define SRC_COMMON_HELPER_HPP

#include "algorithm/algorithm.hpp"

namespace Algorithm {

namespace Helper {

VecInt SplitBatch(int num, int max_batch_size);

void Normalize(VecFloat &feature);

void ResizeWithRatio(const cv::Mat &im_mat, cv::Mat &im_resize,
                     const cv::Size &size);

template <typename T>
float Intersection(const Box<T> &box_a, const Box<T> &box_b);

template <typename T>
float Union(const Box<T> &box_a, const Box<T> &box_b);

template <typename T>
float IoU(const Box<T> &box_a, const Box<T> &box_b);

template <typename T>
std::vector<Box<T>> NMS(const std::vector<Box<T>> &boxes, float iou_threshold);

}  // namespace Helper

}  // namespace Algorithm

#endif  // SRC_COMMON_HELPER_HPP
