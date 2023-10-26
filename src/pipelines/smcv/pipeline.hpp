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

class ICommonSMCVPipeLine : public ICommonPipeLine {
 public:
  explicit ICommonSMCVPipeLine(const Argument& argument) : ICommonPipeLine(argument) {
    pipeline_info_ = argument.GetSingleArgument<std::string>("pipeline_info", "");
  }

  int NumInput() const override { return 2; }

 protected:
  std::string pipeline_info_;
  std::map<std::string, std::shared_ptr<AutoSMCV>> auto_smcv_map_;
  std::function<void(const std::shared_ptr<sm_image>&, void*, void*)> convert_data_ = nullptr;
};

class IResizeSMCVPipeLine : public ICommonSMCVPipeLine {
 public:
  explicit IResizeSMCVPipeLine(const Argument& argument) : ICommonSMCVPipeLine(argument) {}

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override {
    CHECK_EQ(static_cast<int>(inputs.size()), NumInput());
    CHECK_EQ(static_cast<int>(outputs.size()), NumOutput());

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

      const auto& crop_resize_pad = auto_smcv_map_.at("crop_resize_pad");
      im_dst = crop_resize_pad->MakeSMImage(height_, width_, im_src.format);
      crop_resize_pad->Run(sm_vision_crop_resize_pad, &im_src, im_dst.get(),
                           sm_rect_i{0, 0, im_src.width, im_src.height}, sm_inter_type_bilinear,
                           top, bottom, left, right, sm_border_type_constant, pad_val);
    } else {
      const auto& resize = auto_smcv_map_.at("resize");
      im_dst = resize->MakeSMImage(height_, width_, im_src.format);
      resize->Run(sm_vision_resize, &im_src, im_dst.get(), sm_inter_type_bilinear);
    }

    convert_data_(im_dst, outputs[0], const_cast<void*>(inputs[1]));
  }
};

class ITrafficLightSMCVPipeLine : public ICommonSMCVPipeLine {
 public:
  explicit ITrafficLightSMCVPipeLine(const Argument& argument) : ICommonSMCVPipeLine(argument) {
    resize_shape_ = argument.GetRepeatedArgument<int>("resize", {40, 40});
  }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override {
    CHECK_EQ(static_cast<int>(inputs.size()), NumInput());
    CHECK_EQ(static_cast<int>(outputs.size()), NumOutput());

    const auto& im_src = *static_cast<const sm_image*>(inputs[0]);

    CHECK_NOTNULL(im_src.data[0]);
    CHECK(im_src.format == sm_image_format_bgr_888 || im_src.format == sm_image_format_nv12);

    float scale_w = static_cast<float>(width_) / static_cast<float>(resize_shape_[0]);
    float scale_h = static_cast<float>(height_) / static_cast<float>(resize_shape_[1]);

    int height = std::min(im_src.height, im_src.width),
        width = std::max(im_src.height, im_src.width);
    auto roi = sm_rect_i{static_cast<int>(width * (1.f - scale_w) / 2),
                         static_cast<int>(height * (1.f - scale_h) / 2),
                         static_cast<int>(width * scale_w), static_cast<int>(height * scale_h)};

    const auto& crop_resize_pad = auto_smcv_map_.at("crop_resize_pad");
    const auto& transpose = auto_smcv_map_.at("transpose");

    auto im_dst = crop_resize_pad->MakeSMImage(height_, width_, im_src.format);

    std::uint8_t pad_val[SMCV_MAX_CHANNEL_NUM] = {0};
    if (im_src.height < im_src.width) {
      crop_resize_pad->Run(sm_vision_crop_resize_pad, &im_src, im_dst.get(), roi,
                           sm_inter_type_bilinear, 0, 0, 0, 0, sm_border_type_constant, pad_val);
    } else {
      auto im_transpose = transpose->MakeSMImage(height, width, im_src.format);
      transpose->Run(sm_vision_transpose, &im_src, im_transpose.get());
      crop_resize_pad->Run(sm_vision_crop_resize_pad, im_transpose.get(), im_dst.get(), roi,
                           sm_inter_type_bilinear, 0, 0, 0, 0, sm_border_type_constant, pad_val);
    }

    convert_data_(im_dst, outputs[0], const_cast<void*>(inputs[1]));
  }

 protected:
  VecInt resize_shape_;
};

}  // namespace Algorithm

#endif  // SRC_PIPELINES_SMCV_PIPELINE_HPP_
