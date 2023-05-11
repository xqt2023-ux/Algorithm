#include "pipeline.hpp"

namespace Algorithm {

class OpenCVResizePipeLine : public IResizePipeLine {
 public:
  explicit OpenCVResizePipeLine(const Argument& argument) : IResizePipeLine(argument) {}

  std::string Name() const override { return "OpenCVResizePipeLine"; }

  int NumInput() const override { return 1; }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const cv::Mat*>(inputs[0]);

    CHECK(!im_src.empty());
    CHECK(im_src.channels() == 3 || im_src.channels() == 1);

    cv::Mat im_dst;

    if (im_src.rows == height_ && im_src.cols == width_) {
      im_src.copyTo(im_dst);
    } else {
      if (keep_ratio_) {
        float r = std::min(height_ / static_cast<float>(im_src.rows),
                           width_ / static_cast<float>(im_src.cols));

        int im_r_h = static_cast<int>(std::round(im_src.rows * r)),
            im_r_w = static_cast<int>(std::round(im_src.cols * r));

        int pad_h = height_ - im_r_h, pad_w = width_ - im_r_w;

        int bottom = align_center_ ? pad_h / 2 : pad_h;
        int right = align_center_ ? pad_w / 2 : pad_w;
        int top = pad_h - bottom, left = pad_w - right;

        left = align_lo(left, left_alignment_);

        im_dst = cv::Mat(height_, width_, im_src.type(),
                         cv::Scalar(padding_value_[0], padding_value_[1], padding_value_[2]));

        cv::resize(im_src, im_dst(cv::Rect(left, top, im_r_w, im_r_h)), cv::Size(im_r_w, im_r_h));
      } else {
        cv::resize(im_src, im_dst, cv::Size(width_, height_));
      }
    }

    if (!is_bgr_ && im_src.channels() == 3) {
      cv::cvtColor(im_dst, im_dst, cv::COLOR_BGR2RGB);
    }

    ConvertData(im_dst, outputs[0]);
  }

 private:
  void ConvertData(const cv::Mat& src, void* dst) {
    if (src.channels() == 1) {
      if (to_float_) {
        gray_to_gray_f32(src, dst);
      } else {
        gray_to_gray_u8(src, dst);
      }
    } else if (src.channels() == 3) {
      if (in_format_ == "bgr_chw") {
        if (to_float_) {
          bgr_888_to_bgr_p<float>(src, dst);
        } else {
          bgr_888_to_bgr_p<std::uint8_t>(src, dst);
        }
      } else if (in_format_ == "bgr_hwc") {
        CHECK(!to_float_);
        bgr_888_to_bgr_888_u8(src, dst);
      } else if (in_format_ == "nv12") {
        CHECK(!to_float_);
        bgr_888_to_nv12(src, dst);
      } else {
        LOG(FATAL) << "Unsupported input format: " << in_format_;
      }
    } else {
      LOG(FATAL) << "Unsupported input channel number: " << src.channels();
    }
  }

  static void gray_to_gray_f32(const cv::Mat& src, void* dst) {
    auto* dst_data = static_cast<float*>(dst);
    for (int h = 0; h < src.rows; ++h) {
      const auto* src_data = src.ptr<uchar>(h);
      for (int w = 0; w < src.cols; ++w) {
        *dst_data++ = static_cast<float>(*src_data++);
      }
    }
  }

  static void gray_to_gray_u8(const cv::Mat& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src.cols == src.step) {
      std::memcpy(dst_data, src.data, src.rows * src.step);
    } else {
      for (int h = 0; h < src.rows; ++h, dst_data += src.cols) {
        std::memcpy(dst_data, src.ptr<uchar>(h), src.cols);
      }
    }
  }

  template <typename T>
  static void bgr_888_to_bgr_p(const cv::Mat& src, void* dst) {
    int spatial_dim = src.rows * src.cols;
    T* dst_data[3];
    dst_data[0] = static_cast<T*>(dst);
    dst_data[1] = dst_data[0] + spatial_dim;
    dst_data[2] = dst_data[0] + (spatial_dim << 1);
    for (int h = 0; h < src.rows; ++h) {
      const auto* src_data = src.ptr<uchar>(h);
      for (int w = 0; w < src.cols; ++w) {
        *dst_data[0]++ = static_cast<T>(*src_data++);
        *dst_data[1]++ = static_cast<T>(*src_data++);
        *dst_data[2]++ = static_cast<T>(*src_data++);
      }
    }
  }

  static void bgr_888_to_bgr_888_u8(const cv::Mat& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src.channels() * src.cols == src.step) {
      std::memcpy(dst_data, src.data, src.rows * src.step);
    } else {
      for (int h = 0; h < src.rows; ++h, dst_data += src.channels() * src.cols) {
        std::memcpy(dst_data, src.ptr<uchar>(h), src.channels() * src.cols);
      }
    }
  }

  static void bgr_888_to_nv12(const cv::Mat& src, void* dst) {
    cv::Mat src_nv12;
    cv::cvtColor(src, src_nv12, cv::COLOR_BGR2YUV_IYUV);
    cv::merge(std::vector<cv::Mat>{src_nv12.rowRange(src.rows, src.rows * 5 / 4).clone(),
                                   src_nv12.rowRange(src.rows * 5 / 4, src.rows * 3 / 2).clone()},
              cv::Mat(src.rows / 4, src.cols, CV_8UC2, src_nv12.data + src.rows * src_nv12.step));
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src_nv12.channels() * src_nv12.cols == src_nv12.step) {
      std::memcpy(dst_data, src_nv12.data, src_nv12.rows * src_nv12.step);
    } else {
      for (int h = 0; h < src_nv12.rows; ++h, dst_data += src_nv12.cols) {
        std::memcpy(dst_data, src_nv12.ptr<uchar>(h), src_nv12.cols);
      }
    }
  }
};

REGISTER_PIPELINE(OpenCVResizePipeLine, OpenCVResizePipeLine);

}  // namespace Algorithm

namespace Algorithm {

#if defined(USE_SMCV)

class SMCVResizeCPUPipeLine : public ISMCVResizePipeLine {
 public:
  explicit SMCVResizeCPUPipeLine(const Argument& argument) : ISMCVResizePipeLine(argument) {
    if (keep_ratio_) {
      crop_resize_pad_ = std::make_shared<AutoSMCV>(
          R"({"module_name": "CropResizePad", "use_memory_pool": true})", pipeline_info_);
    } else {
      resize_ = std::make_shared<AutoSMCV>(R"({"module_name": "Resize", "use_memory_pool": true})",
                                           pipeline_info_);
    }
  }

  std::string Name() const override { return "SMCVResizeCPUPipeLine"; }

  void ConvertData(const std::shared_ptr<sm_image>& src, void* dst, void* stream) override {
    if (src->format == sm_image_format_gray) {
      if (to_float_) {
        gray_to_gray_f32(src, dst);
      } else {
        gray_to_gray_u8(src, dst);
      }
    } else if (src->format == sm_image_format_bgr_888) {
      if (in_format_ == "bgr_chw") {
        if (to_float_) {
          if (is_bgr_) {
            bgr_888_to_bgr_p<0, float>(src, dst);
          } else {
            bgr_888_to_bgr_p<2, float>(src, dst);
          }
        } else {
          if (is_bgr_) {
            bgr_888_to_bgr_p<0, std::uint8_t>(src, dst);
          } else {
            bgr_888_to_bgr_p<2, std::uint8_t>(src, dst);
          }
        }
      } else if (in_format_ == "bgr_hwc") {
        CHECK(!to_float_);
        if (is_bgr_) {
          bgr_888_to_bgr_888_u8<0>(src, dst);
        } else {
          bgr_888_to_bgr_888_u8<2>(src, dst);
        }
      } else {
        LOG(FATAL) << "Unsupported input format: " << in_format_;
      }
    } else if (src->format == sm_image_format_nv12) {
      CHECK_EQ(in_format_, "nv12");
      nv12_to_nv12_u8(src, dst);
    }
  }

 private:
  static void gray_to_gray_f32(const std::shared_ptr<sm_image>& src, void* dst) {
    auto* dst_data = static_cast<float*>(dst);
    for (int h = 0; h < src->height; ++h) {
      const auto* src_data = src->data[0] + h * src->stride;
      for (int w = 0; w < src->width; ++w) {
        *dst_data++ = static_cast<float>(*src_data++);
      }
    }
  }

  static void gray_to_gray_u8(const std::shared_ptr<sm_image>& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src->width == src->stride) {
      std::memcpy(dst_data, src->data[0], src->height * src->stride);
    } else {
      const auto* src_data = src->data[0];
      for (int h = 0; h < src->height; ++h, src_data += src->stride, dst_data += src->width) {
        std::memcpy(dst_data, src_data, src->width);
      }
    }
  }

  template <int b_idx, typename T>
  static void bgr_888_to_bgr_p(const std::shared_ptr<sm_image>& src, void* dst) {
    int spatial_dim = src->height * src->width;
    T* dst_data[3];
    dst_data[b_idx] = static_cast<T*>(dst);
    dst_data[1] = dst_data[b_idx] + spatial_dim;
    dst_data[2 - b_idx] = dst_data[b_idx] + (spatial_dim << 1);
    for (int h = 0; h < src->height; ++h) {
      const auto* src_data = src->data[0] + h * src->stride;
      for (int w = 0; w < src->width; ++w) {
        *dst_data[0]++ = static_cast<T>(*src_data++);
        *dst_data[1]++ = static_cast<T>(*src_data++);
        *dst_data[2]++ = static_cast<T>(*src_data++);
      }
    }
  }

  template <int b_idx>
  static void bgr_888_to_bgr_888_u8(const std::shared_ptr<sm_image>& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (b_idx == 0) {
      if (src->channel * src->width == src->stride) {
        std::memcpy(dst_data, src->data[0], src->height * src->stride);
      } else {
        const auto* src_data = src->data[0];
        for (int h = 0; h < src->height;
             ++h, src_data += src->stride, dst_data += src->channel * src->width) {
          std::memcpy(dst_data, src_data, src->channel * src->width);
        }
      }
    } else {
      for (int h = 0; h < src->height; ++h) {
        const auto* src_data = src->data[0] + h * src->stride;
        for (int w = 0; w < src->width; ++w, dst_data += 3) {
          dst_data[b_idx] = *src_data++;
          dst_data[1] = *src_data++;
          dst_data[2 - b_idx] = *src_data++;
        }
      }
    }
  }

  static void nv12_to_nv12_u8(const std::shared_ptr<sm_image>& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src->width == src->stride) {
      std::memcpy(dst_data, src->data[0], src->height * src->stride);
      std::memcpy(dst_data + src->height * src->stride, src->data[1],
                  src->height * src->stride / 2);
    } else {
      for (int h = 0; h < src->height; ++h, dst_data += src->width) {
        std::memcpy(dst_data, src->data[0] + h * src->stride, src->width);
      }
      for (int h = 0; h < src->height / 2; ++h, dst_data += src->width) {
        std::memcpy(dst_data, src->data[1] + h * src->stride, src->width);
      }
    }
  }
};

REGISTER_PIPELINE(SMCVResizeCPUPipeLine, SMCVResizeCPUPipeLine);

#endif

}  // namespace Algorithm
