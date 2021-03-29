#ifndef SRC_COMMON_HELPER_HPP_
#define SRC_COMMON_HELPER_HPP_

#include "algorithm/algorithm.hpp"

namespace Algorithm {

namespace Helper {

VecInt SplitBatch(int num, int max_batch_size);

void Normalize(VecFloat& feature);

template <typename T>
void Clip(const Box<T>& box, Box<T>* clip_box, T x_min, T y_min, T x_max,
          T y_max);

template <typename T>
T Size(const Box<T>& box);

template <typename T>
float Intersection(const Box<T>& box_a, const Box<T>& box_b);

template <typename T>
float Union(const Box<T>& box_a, const Box<T>& box_b);

template <typename T>
float IoU(const Box<T>& box_a, const Box<T>& box_b);

template <typename T>
std::vector<Box<T>> NMS(const std::vector<Box<T>>& boxes, float iou_threshold);

}  // namespace Helper

}  // namespace Algorithm

#endif  // SRC_COMMON_HELPER_HPP_
