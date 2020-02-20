#include "helper.hpp"

#include "log.hpp"

#include <algorithm>

namespace Algorithm {

namespace Helper {

VecInt SplitBatch(int num, int max_batch_size) {
  VecInt batch_sizes(num / max_batch_size, max_batch_size);
  auto left = num % max_batch_size;
  if (left != 0) {
    batch_sizes.push_back(left);
  }
  return batch_sizes;
}

void Normalize(VecFloat &feature) {
  double sum_f = 0;
  for (auto f : feature) {
    sum_f += f * f;
  }
  double norm = std::sqrt(sum_f);
  for (auto &f : feature) {
    f /= norm;
  }
}

void ResizeWithRatio(const cv::Mat &im_mat, cv::Mat &im_resize,
                     const cv::Size &size) {
  float r = std::min(size.height / static_cast<float>(im_mat.rows),
                     size.width / static_cast<float>(im_mat.cols));

  int im_r_h = static_cast<int>(im_mat.rows * r),
      im_r_w = static_cast<int>(im_mat.cols * r);

  cv::resize(im_mat, im_resize, cv::Size(im_r_w, im_r_h));
  cv::copyMakeBorder(im_resize, im_resize, 0, size.height - im_r_h, 0,
                     size.width - im_r_w, cv::BORDER_CONSTANT, cv::Scalar(0));
}

template <typename T>
inline T Size(const Box<T> &box) {
  return (box.xmax - box.xmin) * (box.ymax - box.ymin);
}

template <typename T>
inline T BorderOverlap(T a1, T a2, T b1, T b2) {
  auto left = a1 > b1 ? a1 : b1, right = a2 < b2 ? a2 : b2;
  return right - left;
}

template <typename T>
float Intersection(const Box<T> &box_a, const Box<T> &box_b) {
  auto width = BorderOverlap(box_a.xmin, box_a.xmax, box_b.xmin, box_b.xmax);
  auto height = BorderOverlap(box_a.ymin, box_a.ymax, box_b.ymin, box_b.ymax);
  if (width < 0 || height < 0) return 0;
  return width * height;
}

template <typename T>
float Union(const Box<T> &box_a, const Box<T> &box_b) {
  return Size(box_a) + Size(box_b) - Intersection(box_a, box_b);
}

template <typename T>
float IoU(const Box<T> &box_a, const Box<T> &box_b) {
  return Intersection(box_a, box_b) / Union(box_a, box_b);
}

template <typename T>
inline bool SortBoxesAscend(const Box<T> &box_a, const Box<T> &box_b) {
  return box_a.score < box_b.score;
}

template <typename T>
inline bool SortBoxesDescend(const Box<T> &box_a, const Box<T> &box_b) {
  return box_a.score > box_b.score;
}

template <typename T>
std::vector<Box<T>> NMS(const std::vector<Box<T>> &boxes, float iou_threshold) {
  auto all_boxes = boxes;
  std::stable_sort(all_boxes.begin(), all_boxes.end(), SortBoxesDescend<T>);
  for (int i = 0; i < all_boxes.size(); ++i) {
    auto &box_i = all_boxes[i];
    if (box_i.label == -1) continue;
    for (int j = i + 1; j < all_boxes.size(); ++j) {
      auto &box_j = all_boxes[j];
      if (box_j.label == -1 || box_i.label != box_j.label) continue;
      if (IoU(box_i, box_j) > iou_threshold) {
        box_j.label = -1;
      }
    }
  }
  std::vector<Box<T>> out_boxes;
  for (const auto &box : all_boxes) {
    if (box.label != -1) {
      out_boxes.push_back(box);
    }
  }
  all_boxes.clear();
  return out_boxes;
}

// Explicit instantiation
template float Intersection(const BoxI &, const BoxI &);
template float Intersection(const BoxF &, const BoxF &);

template float Union(const BoxI &, const BoxI &);
template float Union(const BoxF &, const BoxF &);

template float IoU(const BoxI &, const BoxI &);
template float IoU(const BoxF &, const BoxF &);

template VecBoxI NMS(const VecBoxI &, float);
template VecBoxF NMS(const VecBoxF &, float);

}  // namespace Helper

}  // namespace Algorithm
