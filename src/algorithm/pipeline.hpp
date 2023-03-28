#ifndef SRC_ALGORITHM_PIPELINE_HPP_
#define SRC_ALGORITHM_PIPELINE_HPP_

#include "interface.hpp"

namespace Algorithm {

class IResizePipeLine : public IPipeLine {
 public:
  explicit IResizePipeLine(const Argument& argument) {
    const auto& in_shape = argument.GetRepeatedArgument<int>("in_shape");
    height_ = in_shape[2], width_ = in_shape[3];
    keep_ratio_ = argument.GetSingleArgument<bool>("keep_ratio", false);
    align_center_ = argument.GetSingleArgument<bool>("align_center", true);
    left_alignment_ = argument.GetSingleArgument<int>("left_alignment", 1);
    is_bgr_ = argument.GetSingleArgument<bool>("is_bgr", true);
    to_float_ = argument.GetSingleArgument<bool>("to_float", true);
    padding_value_ =
        argument.GetRepeatedArgument<float>("padding_value", {0, 0, 0});
  }

  int NumOutput() const override { return 1; }

 protected:
  int height_, width_, left_alignment_;
  bool keep_ratio_, align_center_, is_bgr_, to_float_;
  VecFloat padding_value_;
};

}  // namespace Algorithm

namespace Algorithm {

#if defined(USE_SMCV)

template <int b_idx, int u_idx>
void bgr_to_yuv(const float* bgr, std::uint8_t* yuv) {
  yuv[0] = static_cast<std::uint8_t>(
      std::min(std::max(std::round(0.098 * bgr[b_idx] + 0.504 * bgr[1] +
                                   0.257 * bgr[2 - b_idx] + 16),
                        0.),
               255.));
  yuv[1 + u_idx] = static_cast<std::uint8_t>(
      std::min(std::max(std::round(0.439 * bgr[b_idx] - 0.291 * bgr[1] -
                                   0.148 * bgr[2 - b_idx] + 128),
                        0.),
               255.));
  yuv[2 - u_idx] = static_cast<std::uint8_t>(
      std::min(std::max(std::round(-0.071 * bgr[b_idx] - 0.368 * bgr[1] +
                                   0.439 * bgr[2 - b_idx] + 128),
                        0.),
               255.));
}

class ISMCVResizePipeLine : public IResizePipeLine {
 public:
  explicit ISMCVResizePipeLine(const Argument& argument)
      : IResizePipeLine(argument) {
    pipeline_info_ =
        argument.GetSingleArgument<std::string>("pipeline_info", "");
  }

  int NumInput() const override { return 2; }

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

      left = align_lo(left, left_alignment_), right = pad_w - left;

      if (im_src.format == sm_image_format_nv12) {
        top -= top % 2, bottom -= bottom % 2;
        left -= left % 2, right -= right % 2;
      }

      std::uint8_t pad_val[SMCV_MAX_CHANNEL_NUM] = {0};
      if (im_src.format == sm_image_format_nv12) {
        CHECK_EQ(padding_value_.size(), 3);
        if (is_bgr_) {
          bgr_to_yuv<0, 0>(padding_value_.data(), pad_val);
        } else {
          bgr_to_yuv<2, 0>(padding_value_.data(), pad_val);
        }
      } else {
        for (int n = 0; n < padding_value_.size(); ++n) {
          pad_val[n] = static_cast<std::uint8_t>(std::round(padding_value_[n]));
        }
      }

      im_dst = crop_resize_pad_->MakeSMImage(height_, width_, im_src.format);

      crop_resize_pad_->Run(sm_vision_crop_resize_pad, &im_src, im_dst.get(),
                            sm_rect_i{0, 0, im_src.width, im_src.height},
                            sm_inter_type_bilinear, top, bottom, left, right,
                            sm_border_type_constant, pad_val);
    } else {
      im_dst = resize_->MakeSMImage(height_, width_, im_src.format);

      resize_->Run(sm_vision_resize, &im_src, im_dst.get(),
                   sm_inter_type_bilinear);
    }

    ConvertData(im_dst, outputs[0], const_cast<void*>(inputs[1]));
  }

  virtual void ConvertData(const std::shared_ptr<sm_image>& src, void* dst,
                           void* ctx) = 0;

 protected:
  std::string pipeline_info_;

  std::shared_ptr<AutoSMCV> crop_resize_pad_ = nullptr, resize_ = nullptr;
};

#endif

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PIPELINE_HPP_
