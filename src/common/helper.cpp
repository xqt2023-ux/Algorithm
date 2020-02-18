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

void ConvertData(const cv::Mat &im_mat, float *data, const cv::Rect2f &roi,
                 int channel, int height, int width, int flag, bool transpose) {
  CHECK(!im_mat.empty());
  CHECK_NOTNULL(data);

  int c_ = im_mat.channels(), h_ = im_mat.rows, w_ = im_mat.cols;
  int dst_spatial_dim = height * width;

  if (roi.width <= 1 && roi.height <= 1) {
    if (roi.x < 0 || roi.y < 0 || roi.x + roi.width > 1 ||
        roi.y + roi.height > 1) {
      LOG(FATAL) << "Crop region overflow!";
    }
  } else if (roi.width > 1 && roi.height > 1) {
    if (roi.x < 0 || roi.y < 0 || roi.x + roi.width > w_ ||
        roi.y + roi.height > h_) {
      LOG(FATAL) << "Crop region overflow!";
    }
  } else {
    LOG(FATAL) << "Crop scale must be the same!";
  }

  float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr,
        *data_gray = nullptr;
  if (channel == 3 && flag == 0) {
    // Convert to RRRGGGBBB
    data_r = data;
    data_g = data + dst_spatial_dim;
    data_b = data + (dst_spatial_dim << 1);
  } else if (channel == 3 && flag == 1) {
    // Convert to BBBGGGRRR
    data_r = data + (dst_spatial_dim << 1);
    data_g = data + dst_spatial_dim;
    data_b = data;
  } else if (channel == 1) {
    // Convert to Gray
    data_gray = data;
  } else {
    LOG(FATAL) << "Unsupported flag " << flag;
  }

  auto roi_x = static_cast<int>(roi.width <= 1 ? roi.x * w_ : roi.x);
  auto roi_y = static_cast<int>(roi.height <= 1 ? roi.y * h_ : roi.y);
  auto roi_w = static_cast<int>(roi.width <= 1 ? roi.width * w_ : roi.width);
  auto roi_h = static_cast<int>(roi.height <= 1 ? roi.height * h_ : roi.height);

  cv::Rect cv_roi(roi_x, roi_y, roi_w, roi_h);
  cv::Size cv_size(width, height);

  cv::Mat im_resize;
  if (roi_x != 0 || roi_y != 0 || roi_w != w_ || roi_h != h_) {
    cv::resize(im_mat(cv_roi), im_resize, cv_size);
  } else {
    cv::resize(im_mat, im_resize, cv_size);
  }

  int dst_h = height, dst_w = width;
  if (transpose) {
    cv::transpose(im_resize, im_resize);
    dst_h = width, dst_w = height;
  }

  if (channel == 3) {
    CHECK_EQ(c_, 3);
    for (int h = 0; h < dst_h; ++h) {
      const auto *data_src = im_resize.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_b++ = static_cast<float>(*data_src++);
        *data_g++ = static_cast<float>(*data_src++);
        *data_r++ = static_cast<float>(*data_src++);
      }
    }
  } else if (channel == 1) {
    cv::Mat im_gray;
    if (c_ == 3) {
      cv::cvtColor(im_resize, im_gray, cv::COLOR_BGR2GRAY);
    } else {
      im_gray = im_resize;
    }
    for (int h = 0; h < dst_h; ++h) {
      const auto *data_src = im_gray.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_gray++ = static_cast<float>(*data_src++);
      }
    }
  } else {
    LOG(FATAL) << "Unsupported flag " << flag;
  }
}

cv::Mat ResizeWithRatio(const cv::Mat &im_mat, int height, int width) {
  float im_h = im_mat.rows, im_w = im_mat.cols;

  float r = std::min(height / im_h, width / im_w);

  int im_r_h = static_cast<int>(im_h * r), im_r_w = static_cast<int>(im_w * r);

  cv::Mat im_resize;
  cv::resize(im_mat, im_resize, cv::Size(im_r_w, im_r_h));

  cv::Mat im_out;
  cv::copyMakeBorder(im_resize, im_out, 0, height - im_r_h, 0, width - im_r_w,
                     cv::BORDER_CONSTANT, cv::Scalar(0));

  return im_out;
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
