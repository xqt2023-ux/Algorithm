#include "pipeline.hpp"

#include "external.hpp"

namespace Algorithm {

#if defined(USE_SMCV)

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
__global__ void kernel_bgr_888_to_bgr(int count, int width, int stride,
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

}  // namespace

class SMCVResizeCUDAPipeLine : public ISMCVResizePipeLine {
 public:
  explicit SMCVResizeCUDAPipeLine(const Argument& argument) : ISMCVResizePipeLine(argument) {
    if (keep_ratio_) {
      crop_resize_pad_ = std::make_shared<AutoSMCV>(
          R"({"module_name": "CropResizePad", "device_type": "CUDA", "acc_type": "Npp", "use_memory_pool": true})",
          pipeline_info_);
    } else {
      resize_ = std::make_shared<AutoSMCV>(
          R"({"module_name": "Resize", "device_type": "CUDA", "acc_type": "Npp", "use_memory_pool": true})",
          pipeline_info_);
    }
  }

  std::string Name() const override { return "SMCVResizeCUDAPipeLine"; }

  void ConvertData(const std::shared_ptr<sm_image>& src, void* dst, void* ctx) override {
    auto* context = static_cast<IContext*>(ctx);

    if (src->format == sm_image_format_gray) {
      if (to_float_) {
        gray_to_gray<float>(src, dst, context);
      } else {
        gray_to_gray<std::uint8_t>(src, dst, context);
      }
    } else if (src->format == sm_image_format_bgr_888) {
      if (to_float_) {
        if (is_bgr_) {
          bgr_888_to_bgr<0, float>(src, dst, context);
        } else {
          bgr_888_to_bgr<2, float>(src, dst, context);
        }
      } else {
        if (is_bgr_) {
          bgr_888_to_bgr<0, std::uint8_t>(src, dst, context);
        } else {
          bgr_888_to_bgr<2, std::uint8_t>(src, dst, context);
        }
      }
    }

    context->synchronize();
  }

 private:
  template <typename T>
  static void gray_to_gray(const std::shared_ptr<sm_image>& src, void* dst,
                           const IContext* context) {
    auto* dst_data = static_cast<T*>(dst);
    int count = src->height * src->width;
    kernel_gray_to_gray<<<GetBlocks(count), NumThreads, 0,
                          static_cast<cudaStream_t>(context->stream())>>>(
        count, src->width, src->stride, src->data[0], dst_data);
    CUDA_CHECK(cudaPeekAtLastError());
  }

  template <int b_idx, typename T>
  static void bgr_888_to_bgr(const std::shared_ptr<sm_image>& src, void* dst,
                             const IContext* context) {
    int spatial_dim = src->height * src->width;
    T* dst_data[3];
    dst_data[b_idx] = static_cast<T*>(dst);
    dst_data[1] = dst_data[b_idx] + spatial_dim;
    dst_data[2 - b_idx] = dst_data[b_idx] + (spatial_dim << 1);
    int count = src->height * src->width;
    kernel_bgr_888_to_bgr<<<GetBlocks(count), NumThreads, 0,
                            static_cast<cudaStream_t>(context->stream())>>>(
        count, src->width, src->stride, src->data[0], dst_data[0], dst_data[1], dst_data[2]);
    CUDA_CHECK(cudaPeekAtLastError());
  }
};

REGISTER_PIPELINE(SMCVResizeCUDAPipeLine, SMCVResizeCUDAPipeLine);

#endif

}  // namespace Algorithm
