#include "pipeline.hpp"

#include "interface.hpp"

#include "common/helper.hpp"
#include "common/log.hpp"

#if defined(USE_Simd)
#include "Simd/SimdLib.h"
#endif

namespace Algorithm {

void CommonPipeLine::Run(const std::vector<const void *> &inputs,
                         std::vector<void *> &outputs,
                         std::shared_ptr<Profiler> profiler) {
  INJECT_PROFILER("PipeLine", profiler);

  CHECK_EQ(inputs.size(), NumInput());
  CHECK_EQ(outputs.size(), NumOutput());

  const auto &im_mat = *static_cast<const cv::Mat *>(inputs[0]);
  auto *data = static_cast<float *>(outputs[0]);

  CHECK(!im_mat.empty());
  CHECK_NOTNULL(data);

  int dst_spatial_dim = height_ * width_;

  float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr,
        *data_gray = nullptr;
  if (channel_ == 3 && flag_ == 0) {
    // Convert to RRRGGGBBB
    data_r = data;
    data_g = data + dst_spatial_dim;
    data_b = data + (dst_spatial_dim << 1);
  } else if (channel_ == 3 && flag_ == 1) {
    // Convert to BBBGGGRRR
    data_r = data + (dst_spatial_dim << 1);
    data_g = data + dst_spatial_dim;
    data_b = data;
  } else if (channel_ == 1) {
    // Convert to Gray
    data_gray = data;
  } else {
    LOG(FATAL) << "Unsupported flag " << flag_;
  }

  cv::Mat im_resize;
  if (im_mat.rows == height_ && im_mat.cols == width_) {
    im_resize = im_mat;
  } else {
    if (resize_with_ratio_) {
      float r = std::min(height_ / static_cast<float>(im_mat.rows),
                         width_ / static_cast<float>(im_mat.cols));

      int im_r_h = static_cast<int>(im_mat.rows * r),
          im_r_w = static_cast<int>(im_mat.cols * r);

#if defined(USE_Simd)
      im_resize = cv::Mat(im_r_h, im_r_w, im_mat.type());
      SimdResizeBilinear(im_mat.data, im_mat.cols, im_mat.rows, im_mat.step,
                         im_resize.data, im_resize.cols, im_resize.rows,
                         im_resize.step, im_mat.channels());
#else
      cv::resize(im_mat, im_resize, cv::Size(im_r_w, im_r_h));
#endif

      cv::copyMakeBorder(im_resize, im_resize, 0, height_ - im_r_h, 0,
                         width_ - im_r_w, cv::BORDER_CONSTANT, cv::Scalar(0));
    } else {
#if defined(USE_Simd)
      im_resize = cv::Mat(height_, width_, im_mat.type());
      SimdResizeBilinear(im_mat.data, im_mat.cols, im_mat.rows, im_mat.step,
                         im_resize.data, im_resize.cols, im_resize.rows,
                         im_resize.step, im_mat.channels());
#else
      cv::resize(im_mat, im_resize, cv::Size(width_, height_));
#endif
    }
  }

  int dst_h = height_, dst_w = width_;
  if (transpose_) {
    cv::transpose(im_resize, im_resize);
    dst_h = width_, dst_w = height_;
  }

  int in_c = im_resize.channels();
  CHECK(in_c == 3 || in_c == 1);

  if (channel_ == 3) {
    CHECK_EQ(in_c, 3);
    for (int h = 0; h < dst_h; ++h) {
      const auto *data_src = im_resize.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_b++ = static_cast<float>(*data_src++);
        *data_g++ = static_cast<float>(*data_src++);
        *data_r++ = static_cast<float>(*data_src++);
      }
    }
  } else if (channel_ == 1) {
    if (in_c == 3) {
      cv::cvtColor(im_resize, im_resize, cv::COLOR_BGR2GRAY);
    }
    for (int h = 0; h < dst_h; ++h) {
      const auto *data_src = im_resize.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_gray++ = static_cast<float>(*data_src++);
      }
    }
  } else {
    LOG(FATAL) << "Unsupported flag " << flag_;
  }
}

}  // namespace Algorithm
