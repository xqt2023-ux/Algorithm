#include "pipeline.hpp"

namespace Algorithm {

namespace {

void gray_to_gray_f32(const std::shared_ptr<sm_image>& src, void* dst) {
  auto* dst_data = static_cast<float*>(dst);
  for (int h = 0; h < src->height; ++h) {
    const auto* src_data = src->data[0] + h * src->stride;
    for (int w = 0; w < src->width; ++w) {
      *dst_data++ = static_cast<float>(*src_data++);
    }
  }
}

void gray_to_gray_u8(const std::shared_ptr<sm_image>& src, void* dst) {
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
void bgr_888_to_bgr_p(const std::shared_ptr<sm_image>& src, void* dst) {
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
void bgr_888_to_bgr_888_u8(const std::shared_ptr<sm_image>& src, void* dst) {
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

void nv12_to_nv12_u8(const std::shared_ptr<sm_image>& src, void* dst) {
  auto* dst_data = static_cast<std::uint8_t*>(dst);
  if (src->width == src->stride) {
    std::memcpy(dst_data, src->data[0], src->height * src->stride);
    std::memcpy(dst_data + src->height * src->stride, src->data[1], src->height * src->stride / 2);
  } else {
    for (int h = 0; h < src->height; ++h, dst_data += src->width) {
      std::memcpy(dst_data, src->data[0] + h * src->stride, src->width);
    }
    for (int h = 0; h < src->height / 2; ++h, dst_data += src->width) {
      std::memcpy(dst_data, src->data[1] + h * src->stride, src->width);
    }
  }
}

void convert_data(const std::shared_ptr<sm_image>& src, void* dst, bool is_bgr, bool to_float,
                  const std::string& in_format) {
  if (src->format == sm_image_format_gray) {
    if (to_float) {
      gray_to_gray_f32(src, dst);
    } else {
      gray_to_gray_u8(src, dst);
    }
  } else if (src->format == sm_image_format_bgr_888) {
    if (in_format == "bgr_chw") {
      if (to_float) {
        if (is_bgr) {
          bgr_888_to_bgr_p<0, float>(src, dst);
        } else {
          bgr_888_to_bgr_p<2, float>(src, dst);
        }
      } else {
        if (is_bgr) {
          bgr_888_to_bgr_p<0, std::uint8_t>(src, dst);
        } else {
          bgr_888_to_bgr_p<2, std::uint8_t>(src, dst);
        }
      }
    } else if (in_format == "bgr_hwc") {
      CHECK(!to_float);
      if (is_bgr) {
        bgr_888_to_bgr_888_u8<0>(src, dst);
      } else {
        bgr_888_to_bgr_888_u8<2>(src, dst);
      }
    } else {
      LOG(FATAL) << "Unsupported input format: " << in_format;
    }
  } else if (src->format == sm_image_format_nv12) {
    CHECK_EQ(in_format, "nv12");
    nv12_to_nv12_u8(src, dst);
  }
}

}  // namespace

class ResizeSMCVCPU : public IResizeSMCVPipeLine {
 public:
  explicit ResizeSMCVCPU(const Argument& argument) : IResizeSMCVPipeLine(argument) {
    if (keep_ratio_) {
      auto_smcv_map_["crop_resize_pad"] = std::make_shared<AutoSMCV>(
          R"({"module_name": "CropResizePad", "use_memory_pool": true})", pipeline_info_);
    } else {
      auto_smcv_map_["resize"] = std::make_shared<AutoSMCV>(
          R"({"module_name": "Resize", "use_memory_pool": true})", pipeline_info_);
    }
    convert_data_ = [is_bgr = is_bgr_, to_float = to_float_, &in_format = in_format_](
                        const std::shared_ptr<sm_image>& src, void* dst, void*) {
      return convert_data(src, dst, is_bgr, to_float, in_format);
    };
  }

  std::string Name() const override { return "Resize(SMCV|CPU)"; }
};

REGISTER_PIPELINE_SMCV(Resize, CPU, ResizeSMCVCPU);

class TrafficLightSMCVCPU : public ITrafficLightSMCVPipeLine {
 public:
  explicit TrafficLightSMCVCPU(const Argument& argument) : ITrafficLightSMCVPipeLine(argument) {
    auto_smcv_map_["crop_resize_pad"] = std::make_shared<AutoSMCV>(
        R"({"module_name": "CropResizePad", "use_memory_pool": true})", pipeline_info_);
    auto_smcv_map_["transpose"] = std::make_shared<AutoSMCV>(
        R"({"module_name": "Transpose", "use_memory_pool": true})", pipeline_info_);
    convert_data_ = [is_bgr = is_bgr_, to_float = to_float_, &in_format = in_format_](
                        const std::shared_ptr<sm_image>& src, void* dst, void*) {
      return convert_data(src, dst, is_bgr, to_float, in_format);
    };
  }

  std::string Name() const override { return "TrafficLight(SMCV|CPU)"; }
};

REGISTER_PIPELINE_SMCV(TrafficLight, CPU, TrafficLightSMCVCPU);

}  // namespace Algorithm
