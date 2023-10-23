#ifndef SRC_PIPELINES_SMCV_PIPELINE_HPP_
#define SRC_PIPELINES_SMCV_PIPELINE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

class AutoSMCV {
 public:
  explicit AutoSMCV(const std::string& config_str, const std::string& config_extra_str = "") {
    auto _config_str = config_str;
    if (!config_extra_str.empty()) {
      auto pos = _config_str.find_last_of('}');
      _config_str.insert(pos, ", " + config_extra_str);
    }
    auto res = sm_create_handle(&sm_handle_, _config_str.c_str());
    CHECK_EQ(res, sm_result_ok);
  }
  ~AutoSMCV() {
    auto res = sm_destroy_handle(&sm_handle_);
    CHECK_EQ(res, sm_result_ok);
  }

  template <typename F, typename... Args>
  void Run(F func, Args&&... args) {
    auto res = func(sm_handle_, args...);
    CHECK_EQ(res, sm_result_ok);
  }

  std::shared_ptr<sm_image> MakeSMImage(int height, int width, sm_image_format image_format) const {
    auto image = std::shared_ptr<sm_image>(new sm_image{}, [this](sm_image* ptr) {
      if (ptr != nullptr) {
        auto res = sm_destroy_image(sm_handle_, ptr);
        CHECK_EQ(res, sm_result_ok);
      }
      delete ptr;
    });
    auto res = sm_create_image(sm_handle_, height, width, image_format, image.get());
    CHECK_EQ(res, sm_result_ok);
    return image;
  }

 private:
  sm_handle_t sm_handle_ = nullptr;
};

class ISMCVResizePipeLine : public IResizePipeLine {
 public:
  explicit ISMCVResizePipeLine(const Argument& argument) : IResizePipeLine(argument) {
    pipeline_info_ = argument.GetSingleArgument<std::string>("pipeline_info", "");
  }

  int NumInput() const override { return 2; }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const sm_image*>(inputs[0]);

    CHECK_NOTNULL(im_src.data[0]);
    CHECK(im_src.format == sm_image_format_gray || im_src.format == sm_image_format_bgr_888 ||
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
                            sm_rect_i{0, 0, im_src.width, im_src.height}, sm_inter_type_bilinear,
                            top, bottom, left, right, sm_border_type_constant, pad_val);
    } else {
      im_dst = resize_->MakeSMImage(height_, width_, im_src.format);

      resize_->Run(sm_vision_resize, &im_src, im_dst.get(), sm_inter_type_bilinear);
    }

    ConvertData(im_dst, outputs[0], const_cast<void*>(inputs[1]));
  }

  virtual void ConvertData(const std::shared_ptr<sm_image>& src, void* dst, void* stream) = 0;

 protected:
  std::string pipeline_info_;

  std::shared_ptr<AutoSMCV> crop_resize_pad_ = nullptr, resize_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_PIPELINES_SMCV_PIPELINE_HPP_
