#include "interface.hpp"

namespace Algorithm {

class OpenCVResizePipeLine : public IPipeLine {
 public:
  explicit OpenCVResizePipeLine(const Argument& argument) {
    const auto& in_shape = argument.GetRepeatedArgument<int>("in_shape");
    height_ = in_shape[2], width_ = in_shape[3];
    keep_ratio_ = argument.GetSingleArgument<bool>("keep_ratio", false);
    align_center_ = argument.GetSingleArgument<bool>("align_center", true);
    is_bgr_ = argument.GetSingleArgument<bool>("is_bgr", true);
    padding_value_ =
        argument.GetRepeatedArgument<float>("padding_value", {0, 0, 0});
  }

  std::string Name() const override { return "OpenCVResizePipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const cv::Mat*>(inputs[0]);
    auto& im_dst = *static_cast<cv::Mat*>(outputs[0]);

    CHECK(!im_src.empty());
    CHECK(im_src.channels() == 3 || im_src.channels() == 1);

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

        im_dst = cv::Mat(height_, width_, im_src.type(),
                         cv::Scalar(padding_value_[0], padding_value_[1],
                                    padding_value_[2]));

        cv::resize(im_src, im_dst(cv::Rect(left, top, im_r_w, im_r_h)),
                   cv::Size(im_r_w, im_r_h));
      } else {
        cv::resize(im_src, im_dst, cv::Size(width_, height_));
      }
    }

    if (!is_bgr_ && im_src.channels() == 3) {
      cv::cvtColor(im_dst, im_dst, cv::COLOR_BGR2RGB);
    }
  }

 private:
  int height_, width_;
  bool keep_ratio_, align_center_, is_bgr_;
  VecFloat padding_value_;
};

REGISTER_PIPELINE(OpenCVResizePipeLine, OpenCVResizePipeLine);

class OpenCVConvertPipeLine : public IPipeLine {
 public:
  explicit OpenCVConvertPipeLine(const Argument& argument) {}

  std::string Name() const override { return "OpenCVConvertPipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_mat = *static_cast<const cv::Mat*>(inputs[0]);
    auto* data = static_cast<float*>(outputs[0]);

    CHECK(!im_mat.empty());
    CHECK_NOTNULL(data);

    int channel = im_mat.channels(), height = im_mat.rows, width = im_mat.cols,
        spatial_dim = height * width;

    if (channel == 3) {
      auto *data_c_0 = data, *data_c_1 = data + spatial_dim,
           *data_c_2 = data + (spatial_dim << 1);
      for (int h = 0; h < height; ++h) {
        const auto* data_src = im_mat.ptr<uchar>(h);
        for (int w = 0; w < width; ++w) {
          *data_c_0++ = static_cast<float>(*data_src++);
          *data_c_1++ = static_cast<float>(*data_src++);
          *data_c_2++ = static_cast<float>(*data_src++);
        }
      }
    } else if (channel == 1) {
      for (int h = 0; h < height; ++h) {
        const auto* data_src = im_mat.ptr<uchar>(h);
        for (int w = 0; w < width; ++w) {
          *data++ = static_cast<float>(*data_src++);
        }
      }
    } else {
      LOG(FATAL) << "Unsupported input channel number: " << channel;
    }
  }
};

REGISTER_PIPELINE(OpenCVConvertPipeLine, OpenCVConvertPipeLine);

}  // namespace Algorithm

namespace Algorithm {

#if defined(USE_SMCV)

namespace {

template <int b_idx, int u_idx>
void bgr_to_yuv(const float* bgr, unsigned char* yuv) {
  yuv[0] = static_cast<unsigned char>(
      std::min(std::max(std::round(0.098 * bgr[b_idx] + 0.504 * bgr[1] +
                                   0.257 * bgr[2 - b_idx] + 16),
                        0.),
               255.));
  yuv[1 + u_idx] = static_cast<unsigned char>(
      std::min(std::max(std::round(0.439 * bgr[b_idx] - 0.291 * bgr[1] -
                                   0.148 * bgr[2 - b_idx] + 128),
                        0.),
               255.));
  yuv[2 - u_idx] = static_cast<unsigned char>(
      std::min(std::max(std::round(-0.071 * bgr[b_idx] - 0.368 * bgr[1] +
                                   0.439 * bgr[2 - b_idx] + 128),
                        0.),
               255.));
}

}  // namespace

class SMCVResizePipeLine : public IPipeLine {
 public:
  explicit SMCVResizePipeLine(const Argument& argument) {
    const auto& in_shape = argument.GetRepeatedArgument<int>("in_shape");
    height_ = in_shape[2], width_ = in_shape[3];
    keep_ratio_ = argument.GetSingleArgument<bool>("keep_ratio", false);
    align_center_ = argument.GetSingleArgument<bool>("align_center", true);
    is_bgr_ = argument.GetSingleArgument<bool>("is_bgr", true);
    to_float_ = argument.GetSingleArgument<bool>("to_float", true);
    padding_value_ =
        argument.GetRepeatedArgument<float>("padding_value", {0, 0, 0});

    if (keep_ratio_) {
      crop_resize_pad_ =
          std::make_shared<AutoSMCV>(R"({"module_name": "CropResizePad"})");
    } else {
      resize_ = std::make_shared<AutoSMCV>(R"({"module_name": "Resize"})");
    }
  }

  std::string Name() const override { return "SMCVResizePipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const sm_image*>(inputs[0]);

    CHECK_NOTNULL(im_src.data[0]);
    CHECK(im_src.format == sm_image_format_gray ||
          im_src.format == sm_image_format_bgr_888 ||
          im_src.format == sm_image_format_nv12);

    std::shared_ptr<sm_image> im_dst;

    if (keep_ratio_) {
      float r = std::min(height_ / static_cast<float>(im_src.height),
                         width_ / static_cast<float>(im_src.width));

      int im_r_h = static_cast<int>(std::round(im_src.height * r)),
          im_r_w = static_cast<int>(std::round(im_src.width * r));

      int pad_h = height_ - im_r_h, pad_w = width_ - im_r_w;

      int bottom = align_center_ ? pad_h / 2 : pad_h;
      int right = align_center_ ? pad_w / 2 : pad_w;
      int top = pad_h - bottom, left = pad_w - right;

      unsigned char pad_val[SMCV_MAX_CHANNEL_NUM] = {0};
      if (im_src.format == sm_image_format_nv12) {
        CHECK_EQ(padding_value_.size(), 3);
        if (is_bgr_) {
          bgr_to_yuv<0, 0>(padding_value_.data(), pad_val);
        } else {
          bgr_to_yuv<2, 0>(padding_value_.data(), pad_val);
        }
      } else {
        for (int n = 0; n < padding_value_.size(); ++n) {
          pad_val[n] =
              static_cast<unsigned char>(std::round(padding_value_[n]));
        }
      }

      im_dst = crop_resize_pad_->make_sm_image(height_, width_, im_src.format);

      crop_resize_pad_->Run(sm_vision_crop_resize_pad, &im_src, im_dst.get(),
                            sm_rect_i{0, 0, im_src.width, im_src.height},
                            sm_inter_type_bilinear, top, bottom, left, right,
                            sm_border_type_constant, pad_val);
    } else {
      im_dst = resize_->make_sm_image(height_, width_, im_src.format);

      resize_->Run(sm_vision_resize, &im_src, im_dst.get(),
                   sm_inter_type_bilinear);
    }

    if (im_src.format == sm_image_format_gray) {
      if (to_float_) {
        gray_to_gray_f32(*im_dst, outputs[0]);
      } else {
        gray_to_gray_u8(*im_dst, outputs[0]);
      }
    } else if (im_src.format == sm_image_format_bgr_888) {
      if (to_float_) {
        if (is_bgr_) {
          bgr_888_to_bgr_f32<0>(*im_dst, outputs[0]);
        } else {
          bgr_888_to_bgr_f32<2>(*im_dst, outputs[0]);
        }
      } else {
        if (is_bgr_) {
          bgr_888_to_bgr_u8<0>(*im_dst, outputs[0]);
        } else {
          bgr_888_to_bgr_u8<2>(*im_dst, outputs[0]);
        }
      }
    } else if (im_src.format == sm_image_format_nv12) {
      nv12_to_nv12_u8(*im_dst, outputs[0]);
    }
  }

 private:
  static void gray_to_gray_f32(const sm_image& src, void* dst) {
    auto* dst_data = static_cast<float*>(dst);
    for (int h = 0; h < src.height; ++h) {
      const auto* src_data = src.data[0] + h * src.stride;
      for (int w = 0; w < src.width; ++w) {
        *dst_data++ = static_cast<float>(*src_data++);
      }
    }
  }

  static void gray_to_gray_u8(const sm_image& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src.width == src.stride) {
      std::memcpy(dst_data, src.data[0], src.height * src.stride);
    } else {
      const auto* src_data = src.data[0];
      for (int h = 0; h < src.height;
           ++h, src_data += src.stride, dst_data += src.width) {
        std::memcpy(dst_data, src_data, src.width);
      }
    }
  }

  template <int b_idx>
  static void bgr_888_to_bgr_f32(const sm_image& src, void* dst) {
    int spatial_dim = src.height * src.width;
    float* dst_data[3];
    dst_data[b_idx] = static_cast<float*>(dst);
    dst_data[1] = dst_data[b_idx] + spatial_dim;
    dst_data[2 - b_idx] = dst_data[b_idx] + (spatial_dim << 1);
    for (int h = 0; h < src.height; ++h) {
      const auto* src_data = src.data[0] + h * src.stride;
      for (int w = 0; w < src.width; ++w) {
        *dst_data[0]++ = static_cast<float>(*src_data++);
        *dst_data[1]++ = static_cast<float>(*src_data++);
        *dst_data[2]++ = static_cast<float>(*src_data++);
      }
    }
  }

  template <int b_idx>
  static void bgr_888_to_bgr_u8(const sm_image& src, void* dst) {
    if (b_idx == 0) {
      if (src.channel * src.width == src.stride) {
        std::memcpy(dst, src.data[0], src.height * src.stride);
      } else {
        const auto* src_data = src.data[0];
        auto* dst_data = static_cast<std::uint8_t*>(dst);
        for (int h = 0; h < src.height;
             ++h, src_data += src.stride, dst_data += src.channel * src.width) {
          std::memcpy(dst_data, src_data, src.channel * src.width);
        }
      }
    } else {
      auto* dst_data = static_cast<std::uint8_t*>(dst);
      for (int h = 0; h < src.height; ++h) {
        const auto* src_data = src.data[0] + h * src.stride;
        for (int w = 0; w < src.width; ++w, dst_data += 3) {
          dst_data[b_idx] = *src_data++;
          dst_data[1] = *src_data++;
          dst_data[2 - b_idx] = *src_data++;
        }
      }
    }
  }

  static void nv12_to_nv12_u8(const sm_image& src, void* dst) {
    auto* dst_data = static_cast<std::uint8_t*>(dst);
    if (src.width == src.stride) {
      std::memcpy(dst_data, src.data[0], src.height * src.stride);
      std::memcpy(dst_data + src.height * src.stride, src.data[1],
                  src.height * src.stride / 2);
    } else {
      for (int h = 0; h < src.height; ++h, dst_data += src.width) {
        std::memcpy(dst_data, src.data[0] + h * src.stride, src.width);
      }
      for (int h = 0; h < src.height / 2; ++h, dst_data += src.width) {
        std::memcpy(dst_data, src.data[1] + h * src.stride, src.width);
      }
    }
  }

  int height_, width_;
  bool keep_ratio_, align_center_, is_bgr_, to_float_;
  VecFloat padding_value_;

  std::shared_ptr<AutoSMCV> crop_resize_pad_ = nullptr, resize_ = nullptr;
};

REGISTER_PIPELINE(SMCVResizePipeLine, SMCVResizePipeLine);

#endif

}  // namespace Algorithm
