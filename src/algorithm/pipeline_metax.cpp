#include "pipeline.hpp"

#include <mxsdk/mx.h>

#define MX_CHECK(func)                                                       \
  do {                                                                       \
    mcError_t err = func;                                                    \
    CHECK_EQ(err, mcSuccess) << #func << " failed: " << mcGetErrorName(err); \
  } while (0)

namespace Algorithm {

namespace {

struct MxMemoryDestroy {
  auto operator()(void* ptr) const noexcept -> void { MX_CHECK(mcFree(ptr)); }
};

using MxMemPtr = std::unique_ptr<void, MxMemoryDestroy>;

struct SmImageDestroy {
  explicit SmImageDestroy(sm_handle_t handle) : handle_(handle) {}
  auto operator()(sm_image* img) const noexcept -> void { sm_destroy_image(handle_, img); }
  sm_handle_t handle_ = sm_handle_t();
};

struct SmImage : std::unique_ptr<sm_image, SmImageDestroy> {
  SmImage(sm_image* img, sm_handle_t handle)
      : std::unique_ptr<sm_image, SmImageDestroy>(img, SmImageDestroy(handle)) {}
};

}  // namespace

class SMCVResizeMetaXPipeLine : public ISMCVResizePipeLine {
 public:
  explicit SMCVResizeMetaXPipeLine(const Argument& argument) : ISMCVResizePipeLine(argument) {
    CHECK(!to_float_);
    crop_resize_pad_ = std::make_shared<AutoSMCV>(
        R"({"module_name": "CropResizePad", "device_type": "MetaX", "acc_type": "Base", "use_memory_pool": true})",
        pipeline_info_);
  }

  std::string Name() const override { return "SMCVResizeMetaXPipeLine"; }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override;

  void ConvertData(const std::shared_ptr<sm_image>& src, void* dst, void* ctx) override {
    //
  }

 private:
  auto make_dst(uint8_t* data) -> sm_image {
    auto img = sm_image();
    img.width = width_;
    img.height = height_;
    img.stride = img.width;
    img.format = sm_image_format_bgr_p;
    img.channel = 3;
    img.location = sm_data_location_device;
    img.data[0] = static_cast<uint8_t*>(data);
    img.data[1] = img.data[0] + img.stride * img.height;
    img.data[2] = img.data[1] + img.stride * img.height;
    return img;
  }
};  // class SMCVResizeMetaXPipeLine

REGISTER_PIPELINE(SMCVResizeMetaXPipeLine, SMCVResizeMetaXPipeLine);

template <size_t align, typename T>
auto align_hi(T val) -> T {
  static_assert((align & (align - 1)) == 0, "");
  return (static_cast<size_t>(val) + (align - 1)) / align * align;
}
// FIXME: nv12 的输入对齐要求 4，最小宽度是 32
constexpr auto metax_nv12_align = 64;
constexpr auto metax_bgr_p_align = 32;

template <sm_image_format img_fmt>
auto clone_align(mcStream_t stream, sm_image const& src) -> std::pair<MxMemPtr, sm_image> {
  static_assert(img_fmt == sm_image_format_nv12 || img_fmt == sm_image_format_bgr_p, "");
  CHECK_EQ(img_fmt, src.format);
  auto buf_owner = MxMemPtr();
  auto buf = static_cast<void*>(nullptr);
  auto buf_stride = align_hi<metax_nv12_align>(src.width);
  auto buf_len = buf_stride * src.height * 3 / (img_fmt == sm_image_format_bgr_p ? 1 : 2);
  MX_CHECK(mcMalloc(&buf, buf_len));
  CHECK(buf != nullptr);
  buf_owner.reset(buf);
  auto res = src;
  if (img_fmt == sm_image_format_nv12) {
    auto buf_y = static_cast<uint8_t*>(buf_owner.get());
    auto buf_uv = buf_y + buf_stride * src.height;
    for (auto i = 0; i != src.height; ++i) {
      auto dst = buf_y + buf_stride * i;
      auto s = src.data[0] + src.stride * i;
      MX_CHECK(mcMemcpyAsync(dst, s, src.width, mcMemcpyDeviceToDevice, stream));
    }
    for (auto i = 0; i != src.height / 2; ++i) {
      auto dst = buf_uv + buf_stride * i;
      auto s = src.data[1] + src.stride * i;
      MX_CHECK(mcMemcpyAsync(dst, s, src.width, mcMemcpyDeviceToDevice, stream));
    }
    res.data[0] = buf_y;
    res.data[1] = buf_uv;
  } else {
    for (auto i = 0; i != 3; ++i) {
      auto d_ptr = static_cast<uint8_t*>(buf_owner.get()) + buf_stride * src.height * i;
      for (auto j = 0; j != src.height; ++j) {
        auto dst = d_ptr + buf_stride * j;
        auto s = src.data[i] + src.stride * j;
        MX_CHECK(mcMemcpyAsync(dst, s, src.width, mcMemcpyDeviceToDevice, stream));
      }
      res.data[i] = d_ptr;
    }
  }
  res.stride = buf_stride;
  return {std::move(buf_owner), res};
}

auto copy_2d(mcStream_t stream, sm_image& dst, sm_image const& src) -> void {
  auto dst_param = mcMemcpy2DParams();
  dst_param.width = dst.stride;
  dst_param.height = dst.height * 3;
  dst_param.rect.left = 0;
  dst_param.rect.top = 0;
  dst_param.rect.right = dst.width;
  dst_param.rect.bottom = dst.height * 3;
  dst_param.buffer = dst.data[0];
  auto src_param = mcMemcpy2DParams();
  src_param.width = src.stride;
  src_param.height = src.height * 3;
  src_param.rect.left = 0;
  src_param.rect.top = 0;
  src_param.rect.right = src.width;
  src_param.rect.bottom = src.height * 3;
  src_param.buffer = src.data[0];
  MX_CHECK(mcMemcpy2DAsync(&dst_param, &src_param, stream));
}

void SMCVResizeMetaXPipeLine::Run(const std::vector<const void*> inputs,
                                  std::vector<void*> outputs) {
  CHECK_EQ(inputs.size(), NumInput());
  CHECK_EQ(outputs.size(), NumOutput());

  auto im_src = *static_cast<sm_image const*>(inputs[0]);
  CHECK_NOTNULL(im_src.data[0]);
  CHECK_EQ(im_src.format, sm_image_format_nv12);

  auto im_dst = this->make_dst(static_cast<uint8_t*>(outputs[0]));

  auto pad_t = 0, pad_b = 0, pad_l = 0, pad_r = 0;
  if (keep_ratio_) {
    if (im_src.width * im_dst.height <= im_dst.width * im_src.height) {
      auto width = im_src.width * im_dst.height / im_src.height;
      pad_l = (im_dst.width - width) / 2;
      pad_r = im_dst.width - width - pad_l;
    } else {
      auto height = im_src.height * im_dst.width / im_src.width;
      pad_t = (im_dst.height - height) / 2;
      pad_b = im_dst.height - height - pad_t;
    }
  }

  auto pad_val = std::array<uint8_t, SMCV_MAX_CHANNEL_NUM>();
  for (auto i = 0u; i != padding_value_.size(); ++i) {
    pad_val[i] = std::round(padding_value_[i]);
  }

  // auto src_buf_owner = MxMemPtr();
  auto stream = static_cast<mcStream_t>(const_cast<void*>(inputs[1]));

  // FIXME: 应该检查 stride 是否满足对齐要求，不需要检查 width 和 stride 是否相等
  CHECK_EQ(im_src.format, sm_image_format_nv12);
  // if (align_hi<metax_nv12_align>(im_src.width) != im_src.stride) {
  //   auto res = clone_align<sm_image_format_nv12>(stream, im_src);
  //   src_buf_owner = std::move(res.first);
  //   im_src = res.second;
  //   MX_CHECK(mcStreamSynchronize(stream));
  // }
  // CHECK_EQ(align_hi<metax_nv12_align>(im_src.width), im_src.stride);

  CHECK_EQ(im_dst.format, sm_image_format_bgr_p);
  auto ref_dst = im_dst;
  auto dst_buf_owner = SmImage(nullptr, crop_resize_pad_->sm_handle());
  if (align_hi<metax_bgr_p_align>(ref_dst.width) != ref_dst.stride) {
    crop_resize_pad_->Run(sm_create_image, ref_dst.height,
                          align_hi<metax_bgr_p_align>(ref_dst.width), ref_dst.format, &ref_dst);
    ref_dst.width = im_dst.width;
    dst_buf_owner.reset(&ref_dst);
  }
  CHECK_EQ(align_hi<metax_bgr_p_align>(ref_dst.width), ref_dst.stride);

  crop_resize_pad_->Run(sm_vision_crop_resize_pad, &im_src, &ref_dst,
                        sm_rect_i{0, 0, im_src.width, im_src.height}, sm_inter_type_nearest, pad_t,
                        pad_b, pad_l, pad_r, sm_border_type_constant, pad_val.data());

  if (dst_buf_owner != nullptr) {
    copy_2d(stream, im_dst, ref_dst);
    MX_CHECK(mcStreamSynchronize(stream));
  }
}

}  // namespace Algorithm
