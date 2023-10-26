#include "pipeline.hpp"

#include "algorithm/external.hpp"

namespace Algorithm {

namespace {

template <typename T>
__global__ void kernel_gray_to_gray(int count, int width, int stride, const std::uint8_t* gray_src,
                                    T* gray_dst) {
  CUDA_KERNEL_LOOP(globalid, count) {
    int w_out = globalid % width;
    int h_out = globalid / width;

    gray_dst[globalid] = static_cast<T>(gray_src[h_out * stride + w_out]);
  }
}

template <typename T>
__global__ void kernel_bgr_888_to_bgr_p(int count, int width, int stride,
                                        const std::uint8_t* bgr_data, T* b_data, T* g_data,
                                        T* r_data) {
  CUDA_KERNEL_LOOP(globalid, count) {
    int w_out = globalid % width;
    int h_out = globalid / width;

    bgr_data += h_out * stride + 3 * w_out;

    b_data[globalid] = static_cast<T>(bgr_data[0]);
    g_data[globalid] = static_cast<T>(bgr_data[1]);
    r_data[globalid] = static_cast<T>(bgr_data[2]);
  }
}

template <int b_idx>
__global__ void kernel_bgr_888_to_bgr_888_u8(int count, int width, int stride,
                                             const std::uint8_t* bgr_src, std::uint8_t* bgr_dst) {
  CUDA_KERNEL_LOOP(globalid, count) {
    int w_out = globalid % width;
    int h_out = globalid / width;

    bgr_src += h_out * stride + 3 * w_out;
    bgr_dst += h_out * width + 3 * w_out;

    bgr_dst[b_idx] = bgr_src[0];
    bgr_dst[1] = bgr_src[1];
    bgr_dst[2 - b_idx] = bgr_src[2];
  }
}

template <typename T>
__device__ void yuv_to_bgr(std::uint8_t y, std::uint8_t u, std::uint8_t v, T* b, T* g, T* r) {
  float ry = 1.164f * max(0, static_cast<int>(y) - 16);
  int ru = static_cast<int>(u) - 128, rv = static_cast<int>(v) - 128;
  *b = static_cast<T>(min(max(ry + 2.018f * ru, 0.f), 255.f));
  *g = static_cast<T>(min(max(ry + 0.391f * ru + 0.813 * rv, 0.f), 255.f));
  *r = static_cast<T>(min(max(ry + 1.596f * rv, 0.f), 255.f));
}

template <typename T>
__global__ void kernel_nv12_to_bgr_p(int count, int width, int stride, const std::uint8_t* y_data,
                                     const std::uint8_t* uv_data, T* b_data, T* g_data, T* r_data) {
  CUDA_KERNEL_LOOP(globalid, count) {
    int w_out = globalid % width;
    int h_out = globalid / width;

    y_data += h_out * stride + w_out;
    uv_data += h_out / 2 * stride + w_out / 2 * 2;
    b_data += h_out * width + w_out;
    g_data += h_out * width + w_out;
    r_data += h_out * width + w_out;

    yuv_to_bgr(y_data[0], uv_data[0], uv_data[1], b_data, g_data, r_data);
  }
}

template <typename T>
void gray_to_gray(const std::shared_ptr<sm_image>& src, void* dst, void* stream) {
  int count = src->height * src->width;
  kernel_gray_to_gray<<<GetBlocks(count), NumThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      count, src->width, src->stride, src->data[0], static_cast<T*>(dst));
  CUDA_CHECK(cudaPeekAtLastError());
}

template <int b_idx, typename T>
void bgr_888_to_bgr_p(const std::shared_ptr<sm_image>& src, void* dst, void* stream) {
  int count = src->height * src->width;
  T* dst_data[3];
  dst_data[b_idx] = static_cast<T*>(dst);
  dst_data[1] = dst_data[b_idx] + count;
  dst_data[2 - b_idx] = dst_data[b_idx] + (count << 1);
  kernel_bgr_888_to_bgr_p<<<GetBlocks(count), NumThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      count, src->width, src->stride, src->data[0], dst_data[0], dst_data[1], dst_data[2]);
  CUDA_CHECK(cudaPeekAtLastError());
}

template <int b_idx>
void bgr_888_to_bgr_888_u8(const std::shared_ptr<sm_image>& src, void* dst, void* stream) {
  int count = src->height * src->width;
  kernel_bgr_888_to_bgr_888_u8<b_idx>
      <<<GetBlocks(count), NumThreads, 0, static_cast<cudaStream_t>(stream)>>>(
          count, src->width, src->stride, src->data[0], static_cast<std::uint8_t*>(dst));
  CUDA_CHECK(cudaPeekAtLastError());
}

template <int b_idx, typename T>
void nv12_to_bgr_p(const std::shared_ptr<sm_image>& src, void* dst, void* stream) {
  int count = src->height * src->width;
  T* dst_data[3];
  dst_data[b_idx] = static_cast<T*>(dst);
  dst_data[1] = dst_data[b_idx] + count;
  dst_data[2 - b_idx] = dst_data[b_idx] + (count << 1);
  kernel_nv12_to_bgr_p<<<GetBlocks(count), NumThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      count, src->width, src->stride, src->data[0], src->data[1], dst_data[0], dst_data[1],
      dst_data[2]);
  CUDA_CHECK(cudaPeekAtLastError());
}

void convert_data(const std::shared_ptr<sm_image>& src, void* dst, void* stream, bool is_bgr,
                  bool to_float, const std::string& in_format) {
  if (src->format == sm_image_format_gray) {
    if (to_float) {
      gray_to_gray<float>(src, dst, stream);
    } else {
      gray_to_gray<std::uint8_t>(src, dst, stream);
    }
  } else if (src->format == sm_image_format_bgr_888) {
    if (in_format == "bgr_chw") {
      if (to_float) {
        if (is_bgr) {
          bgr_888_to_bgr_p<0, float>(src, dst, stream);
        } else {
          bgr_888_to_bgr_p<2, float>(src, dst, stream);
        }
      } else {
        if (is_bgr) {
          bgr_888_to_bgr_p<0, std::uint8_t>(src, dst, stream);
        } else {
          bgr_888_to_bgr_p<2, std::uint8_t>(src, dst, stream);
        }
      }
    } else if (in_format == "bgr_hwc") {
      CHECK(!to_float);
      if (is_bgr) {
        bgr_888_to_bgr_888_u8<0>(src, dst, stream);
      } else {
        bgr_888_to_bgr_888_u8<2>(src, dst, stream);
      }
    } else {
      LOG(FATAL) << "Unsupported input format: " << in_format;
    }
  } else if (src->format == sm_image_format_nv12) {
    CHECK_EQ(in_format, "bgr_chw");
    if (to_float) {
      if (is_bgr) {
        nv12_to_bgr_p<0, float>(src, dst, stream);
      } else {
        nv12_to_bgr_p<2, float>(src, dst, stream);
      }
    } else {
      if (is_bgr) {
        nv12_to_bgr_p<0, std::uint8_t>(src, dst, stream);
      } else {
        nv12_to_bgr_p<2, std::uint8_t>(src, dst, stream);
      }
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

}  // namespace

class ResizeSMCVCUDA : public IResizeSMCVPipeLine {
 public:
  explicit ResizeSMCVCUDA(const Argument& argument) : IResizeSMCVPipeLine(argument) {
    if (keep_ratio_) {
      auto_smcv_map_["crop_resize_pad"] = std::make_shared<AutoSMCV>(
          R"({"module_name": "CropResizePad", "device_type": "CUDA", "acc_type": "Npp", "use_memory_pool": true})",
          pipeline_info_);
    } else {
      auto_smcv_map_["resize"] = std::make_shared<AutoSMCV>(
          R"({"module_name": "Resize", "device_type": "CUDA", "acc_type": "Npp", "use_memory_pool": true})",
          pipeline_info_);
    }
    convert_data_ = [is_bgr = is_bgr_, to_float = to_float_, &in_format = in_format_](
                        const std::shared_ptr<sm_image>& src, void* dst, void* stream) {
      return convert_data(src, dst, stream, is_bgr, to_float, in_format);
    };
  }

  std::string Name() const override { return "Resize(SMCV|CUDA)"; }
};

REGISTER_PIPELINE_SMCV(Resize, CUDA, ResizeSMCVCUDA);

class TrafficLightSMCVCUDA : public ITrafficLightSMCVPipeLine {
 public:
  explicit TrafficLightSMCVCUDA(const Argument& argument) : ITrafficLightSMCVPipeLine(argument) {
    auto_smcv_map_["crop_resize_pad"] = std::make_shared<AutoSMCV>(
        R"({"module_name": "CropResizePad", "device_type": "CUDA", "acc_type": "Base", "use_memory_pool": true})",
        pipeline_info_);
    auto_smcv_map_["transpose"] = std::make_shared<AutoSMCV>(
        R"({"module_name": "Transpose", "device_type": "CUDA", "acc_type": "Base", "use_memory_pool": true})",
        pipeline_info_);
    convert_data_ = [is_bgr = is_bgr_, to_float = to_float_, &in_format = in_format_](
                        const std::shared_ptr<sm_image>& src, void* dst, void* stream) {
      return convert_data(src, dst, stream, is_bgr, to_float, in_format);
    };
  }

  std::string Name() const override { return "TrafficLight(SMCV|CUDA)"; }
};

REGISTER_PIPELINE_SMCV(TrafficLight, CUDA, TrafficLightSMCVCUDA);

}  // namespace Algorithm
