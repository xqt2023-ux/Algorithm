#ifndef SRC_COMMON_HELPER_HPP
#define SRC_COMMON_HELPER_HPP

#include "type.hpp"

#include <opencv2/opencv.hpp>

#include <string>

#define MAX_BATCH_SIZE 10

namespace Algorithm {

namespace Helper {

void ConvertData(const cv::Mat &im_mat, float *data, const cv::Rect2f &roi,
                 int channel, int height, int width, int flag = 1,
                 bool transpose = false);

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
