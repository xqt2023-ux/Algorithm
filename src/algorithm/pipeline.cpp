#include "pipeline.hpp"

#include "interface.hpp"

#include "common/helper.hpp"
#include "common/log.hpp"

#if defined(USE_Simd)
#include "Simd/SimdLib.h"
#endif

namespace Algorithm {

bool IPipeLine::CanRunAsync() const {
  return thread_pool_ != nullptr && !thread_pool_->empty();
}

void IPipeLine::CreateThreadPool(int num_threads) {
  thread_pool_ = std::make_shared<ThreadPool>(num_threads);
}

void IPipeLine::RunAsync(const std::vector<const void*>& inputs,
                         std::vector<void*>& outputs) {
  CHECK_NOTNULL(thread_pool_);

  futures_.emplace_back(thread_pool_->enqueue(
      [this](const std::vector<const void*>& inputs,
             std::vector<void*>& outputs) {
        this->Run(inputs, outputs, nullptr);
      },
      inputs, outputs));
}

void IPipeLine::Sync() {
  for (auto& future : futures_) {
    future.get();
  }
  futures_.clear();
}

void CommonPipeLine::Run(const std::vector<const void*>& inputs,
                         std::vector<void*>& outputs,
                         std::shared_ptr<Profiler> profiler) {
  INJECT_PROFILER("PipeLine", profiler);

  CHECK_EQ(inputs.size(), NumInput());
  CHECK_EQ(outputs.size(), NumOutput());

  const auto& im_mat = *static_cast<const cv::Mat*>(inputs[0]);
  auto* data = static_cast<float*>(outputs[0]);

  CHECK(!im_mat.empty());
  CHECK_NOTNULL(data);

  CHECK(im_mat.channels() == 3 || im_mat.channels() == 1);
  CHECK(channel_ == 3 || channel_ == 1);

  cv::Mat im_proc;
  if (im_mat.rows == height_ && im_mat.cols == width_) {
    im_proc = im_mat;
  } else {
    if (resize_with_ratio_) {
      float r = std::min(height_ / static_cast<float>(im_mat.rows),
                         width_ / static_cast<float>(im_mat.cols));

      int im_r_h = static_cast<int>(im_mat.rows * r),
          im_r_w = static_cast<int>(im_mat.cols * r);

#if defined(USE_Simd)
      im_proc = cv::Mat(im_r_h, im_r_w, im_mat.type());
      SimdResizeBilinear(im_mat.data, im_mat.cols, im_mat.rows, im_mat.step,
                         im_proc.data, im_proc.cols, im_proc.rows, im_proc.step,
                         im_mat.channels());
#else
      cv::resize(im_mat, im_proc, cv::Size(im_r_w, im_r_h));
#endif

      cv::copyMakeBorder(im_proc, im_proc, 0, height_ - im_r_h, 0,
                         width_ - im_r_w, cv::BORDER_CONSTANT, cv::Scalar(0));
    } else {
#if defined(USE_Simd)
      im_proc = cv::Mat(height_, width_, im_mat.type());
      SimdResizeBilinear(im_mat.data, im_mat.cols, im_mat.rows, im_mat.step,
                         im_proc.data, im_proc.cols, im_proc.rows, im_proc.step,
                         im_mat.channels());
#else
      cv::resize(im_mat, im_proc, cv::Size(width_, height_));
#endif
    }
  }

  if (channel_ == 3) {
    CHECK_EQ(im_proc.channels(), 3);

    int dst_spatial_dim = height_ * width_;

    float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr;
    if (flag_ == 0) {
      // Convert to RRRGGGBBB
      data_r = data;
      data_g = data + dst_spatial_dim;
      data_b = data + (dst_spatial_dim << 1);
    } else if (flag_ == 1) {
      // Convert to BBBGGGRRR
      data_r = data + (dst_spatial_dim << 1);
      data_g = data + dst_spatial_dim;
      data_b = data;
    } else {
      LOG(FATAL) << "Unsupported flag " << flag_;
    }

    for (int h = 0; h < im_proc.rows; ++h) {
      const auto* data_src = im_proc.ptr<uchar>(h);
      for (int w = 0; w < im_proc.cols; ++w) {
        *data_b++ = static_cast<float>(*data_src++);
        *data_g++ = static_cast<float>(*data_src++);
        *data_r++ = static_cast<float>(*data_src++);
      }
    }
  } else {
    if (im_proc.channels() == 3) {
      cv::cvtColor(im_proc, im_proc, cv::COLOR_BGR2GRAY);
    }

    for (int h = 0; h < im_proc.rows; ++h) {
      const auto* data_src = im_proc.ptr<uchar>(h);
      for (int w = 0; w < im_proc.cols; ++w) {
        *data++ = static_cast<float>(*data_src++);
      }
    }
  }
}

}  // namespace Algorithm
