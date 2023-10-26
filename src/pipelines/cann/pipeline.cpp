#include "common.hpp"

namespace Algorithm {

class ResizeSMCVCANN : public ICommonPipeLine {
 public:
  explicit ResizeSMCVCANN(const Argument& argument) : ICommonPipeLine(argument) {
    context_ = CreateContext("CANN", argument);

    channel_desc_ = CANN_DVPP_CREATE(ChannelDesc);
    CHECK_NOTNULL(channel_desc_);
    CANN_CHECK(acldvppCreateChannel(channel_desc_.get()));
    input_pic_desc_ = CANN_DVPP_CREATE(PicDesc);
    CHECK_NOTNULL(input_pic_desc_);
    output_pic_desc_ = CANN_DVPP_CREATE(PicDesc);
    CHECK_NOTNULL(output_pic_desc_);
    resize_config_ = CANN_DVPP_CREATE(ResizeConfig);
    CHECK_NOTNULL(resize_config_);

    left_alignment_ = argument.GetSingleArgument<int>("left_alignment", 16);
    if (!argument.HasArgument("left_alignment")) {
      const_cast<Argument&>(argument).AddSingleArgument<int>("left_alignment", left_alignment_);
    }
  }
  ~ResizeSMCVCANN() override {
    context_->switch_device();
    CANN_CHECK(acldvppDestroyChannel(channel_desc_.get()));
  }

  std::string Name() const override { return "Resize(SMCV|CANN)"; }

  int NumInput() const override { return 2; }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override {
    CHECK_EQ(static_cast<int>(inputs.size()), NumInput());
    CHECK_EQ(static_cast<int>(outputs.size()), NumOutput());

    const auto& im_src = *static_cast<const sm_image*>(inputs[0]);
    sm_image im_dst{3, height_, width_, width_, im_src.format};
    im_dst.data[0] = static_cast<unsigned char*>(outputs[0]);
    if (im_src.format == sm_image_format_bgr_888 || im_src.format == sm_image_format_rgb_888) {
      im_dst.stride = width_ * 3;
    } else if (im_src.format == sm_image_format_nv12 || im_src.format == sm_image_format_nv21) {
      im_dst.data[1] = im_dst.data[0] + height_ * width_;
    }

    CHECK_NOTNULL(im_src.data[0]);
    CHECK(sm_image_to_dvpp_pic_desc(im_src, input_pic_desc_.get()));
    CHECK(sm_image_to_dvpp_pic_desc(im_dst, output_pic_desc_.get()));

    context_->switch_device();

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

      int past_l = left, past_t = top;
      int past_r = width_ - right - 1, past_b = height_ - bottom - 1;

      // must be even
      past_l += past_l % 2, past_t += past_t % 2;
      // must be odd
      past_r += past_r % 2 - 1, past_b += past_b % 2 - 1;

      auto crop_config = CANN_DVPP_CREATE(RoiConfig, 0, im_src.width - 1, 0, im_src.height - 1);
      auto past_config = CANN_DVPP_CREATE(RoiConfig, past_l, past_r, past_t, past_b);

      CANN_CHECK(acldvppVpcCropResizePasteAsync(
          channel_desc_.get(), input_pic_desc_.get(), output_pic_desc_.get(), crop_config.get(),
          past_config.get(), resize_config_.get(), context_->stream()));

      if (top > 0 || bottom > 0 || left > 0 || right > 0) {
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

        pad_constant(
            shallow_crop(im_dst, {left, top, width_ - left - right, height_ - top - bottom}),
            &im_dst, top, bottom, left, right, pad_val);
      }
    } else {
      CANN_CHECK(acldvppVpcResizeAsync(channel_desc_.get(), input_pic_desc_.get(),
                                       output_pic_desc_.get(), resize_config_.get(),
                                       context_->stream()));
    }

    context_->synchronize();
  }

 private:
  void pad_constant(const sm_image& src, sm_image* dst, int pad_t, int pad_b, int pad_l, int pad_r,
                    const std::uint8_t* pad_val) {
    auto* allocator = context_->allocator();

    if (src.format == sm_image_format_bgr_888 || src.format == sm_image_format_rgb_888) {
      std::vector<unsigned char> pad_val_w(3 * dst->width);
      auto* pad_val_w_data = pad_val_w.data();
      for (int w = 0; w < dst->width; ++w, pad_val_w_data += 3) {
        std::memcpy(pad_val_w_data, pad_val, 3 * sizeof(unsigned char));
      }

      for (int h = 0; h < dst->height; ++h) {
        auto* dst_data = dst->data[0] + h * dst->stride;
        if (h < pad_t || h >= pad_t + src.height) {
          allocator->write(3 * dst->width, pad_val_w.data(), dst_data, context_->stream());
        } else {
          if (pad_l > 0) {
            allocator->write(3 * pad_l, pad_val_w.data(), dst_data, context_->stream());
          }
          if (pad_r > 0) {
            allocator->write(3 * pad_r, pad_val_w.data(), dst_data + 3 * (pad_l + src.width),
                             context_->stream());
          }
        }
      }
    } else if (src.format == sm_image_format_gray || src.format == sm_image_format_bgr_p ||
               src.format == sm_image_format_rgb_p) {
      for (int c = 0; c < dst->channel; ++c) {
        for (int h = 0; h < dst->height; ++h) {
          auto* dst_data = dst->data[c] + h * dst->stride;
          if (h < pad_t || h >= pad_t + src.height) {
            allocator->set(dst->width, pad_val[c], dst_data, context_->stream());
          } else {
            if (pad_l > 0) {
              allocator->set(pad_l, pad_val[c], dst_data, context_->stream());
            }
            if (pad_r > 0) {
              allocator->set(pad_r, pad_val[c], dst_data + pad_l + src.width, context_->stream());
            }
          }
        }
      }
    } else if (src.format == sm_image_format_nv12 || src.format == sm_image_format_nv21) {
      std::vector<unsigned char> pad_val_w(2 * dst->width);
      auto* pad_val_w_data = pad_val_w.data();
      for (int w = 0; w < dst->width; ++w, pad_val_w_data += 2) {
        std::memcpy(pad_val_w_data, &pad_val[1], 2 * sizeof(unsigned char));
      }

      for (int h = 0; h < dst->height; ++h) {
        auto* dst_data = dst->data[0] + h * dst->stride;
        if (h < pad_t || h >= pad_t + src.height) {
          allocator->set(dst->width, pad_val[0], dst_data, context_->stream());
        } else {
          if (pad_l > 0) {
            allocator->set(pad_l, pad_val[0], dst_data, context_->stream());
          }
          if (pad_r > 0) {
            allocator->set(pad_r, pad_val[0], dst_data + pad_l + src.width, context_->stream());
          }
        }
      }

      for (int h = 0; h < dst->height / 2; ++h) {
        auto* dst_data = dst->data[1] + h * dst->stride;
        if (h < pad_t / 2 || h >= (pad_t + src.height) / 2) {
          allocator->write(dst->width, pad_val_w.data(), dst_data, context_->stream());
        } else {
          if (pad_l > 0) {
            allocator->write(pad_l, pad_val_w.data(), dst_data, context_->stream());
          }
          if (pad_r > 0) {
            allocator->write(pad_r, pad_val_w.data(), dst_data + pad_l + src.width,
                             context_->stream());
          }
        }
      }
    }
  }

  int left_alignment_;
  std::shared_ptr<IContext> context_ = nullptr;
  std::shared_ptr<acldvppChannelDesc> channel_desc_ = nullptr;
  std::shared_ptr<acldvppPicDesc> input_pic_desc_ = nullptr;
  std::shared_ptr<acldvppPicDesc> output_pic_desc_ = nullptr;
  std::shared_ptr<acldvppResizeConfig> resize_config_ = nullptr;
};

REGISTER_PIPELINE_SMCV(Resize, CANN, ResizeSMCVCANN);

}  // namespace Algorithm
