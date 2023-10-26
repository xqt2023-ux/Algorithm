#include "common.hpp"

#include <algorithm/interface.hpp>
#include <algorithm/pipeline.hpp>

namespace Algorithm {

namespace {

struct MxMemoryDestroy {
  auto operator()(void* ptr) const noexcept -> void { MX_CHECK(mcFree(ptr)); }
};

using MxMemPtr = std::unique_ptr<void, MxMemoryDestroy>;

struct MemoryPoolFree {
  MemoryPoolFree() = default;
  explicit MemoryPoolFree(IMemoryPool* pool) : pool_(pool) {}
  auto operator()(void* ptr) const noexcept -> void { pool_->free(ptr); }
  IMemoryPool* pool_ = nullptr;
};

using PoolMemPtr = std::unique_ptr<void, MemoryPoolFree>;

}  // namespace

class MetaXPipeLine : public ICommonPipeLine {
 public:
  explicit MetaXPipeLine(const Argument& argument) : ICommonPipeLine(argument) {
    CHECK(!to_float_);
    for (auto i = 0u; i != padding_value_.size(); ++i) {
      pad_val_u8_[i] = std::round(padding_value_[i]);
    }
    memory_pool_ = metax_create_memory_pool();
  }

  std::string Name() const override { return "Resize(SMCV|MetaX)"; }

  int NumInput() const override { return 2; }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override;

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

 private:
  std::array<uint8_t, SMCV_MAX_CHANNEL_NUM> pad_val_u8_ = {};
  std::unique_ptr<MemoryPool> memory_pool_;
};  // class MetaXPipeLine

REGISTER_PIPELINE_SMCV(Resize, MetaX, MetaXPipeLine);

template <size_t align, typename T>
auto align_hi(T val) -> T {
  static_assert((align & (align - 1)) == 0, "");
  return (static_cast<size_t>(val) + (align - 1)) / align * align;
}

constexpr auto metax_in_nv12_min_w = 32;
constexpr auto metax_in_nv12_align = 4;
constexpr auto metax_out_bgr_p_min_w = 32;
constexpr auto metax_out_bgr_p_align = 32;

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

auto create_bgr_p_aligned(IMemoryPool& pool, int width, int height)
    -> std::pair<sm_image, PoolMemPtr> {
  auto stride = align_hi<metax_out_bgr_p_align>(width);
  auto mem_ptr = pool.malloc(stride * height * 3);
  auto mem = PoolMemPtr(mem_ptr, MemoryPoolFree(&pool));
  auto img = sm_image();
  img.width = width;
  img.height = height;
  img.stride = stride;
  img.channel = 3;
  img.format = sm_image_format_bgr_p;
  img.location = sm_data_location_device;
  img.data[0] = static_cast<uint8_t*>(mem_ptr);
  img.data[1] = img.data[0] + stride * height;
  img.data[2] = img.data[1] + stride * height;
  return {img, std::move(mem)};
}

void MetaXPipeLine::Run(const std::vector<const void*> inputs, std::vector<void*> outputs) {
  CHECK_EQ(static_cast<int>(inputs.size()), NumInput());
  CHECK_EQ(static_cast<int>(outputs.size()), NumOutput());

  auto im_src = *static_cast<sm_image const*>(inputs[0]);
  CHECK_NOTNULL(im_src.data[0]);
  CHECK_EQ(im_src.format, sm_image_format_nv12);
  CHECK_EQ(im_src.location, sm_data_location_device);
  CHECK_LE(metax_in_nv12_min_w, im_src.stride);
  CHECK(im_src.stride % metax_in_nv12_align == 0);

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

  auto stream = static_cast<mcStream_t>(const_cast<void*>(inputs[1]));

  auto ref_dst = im_dst;
  auto dst_buf_owner = PoolMemPtr();
  if (ref_dst.width < metax_out_bgr_p_min_w || ref_dst.width % metax_out_bgr_p_align != 0) {
    auto res = create_bgr_p_aligned(*memory_pool_, ref_dst.width, ref_dst.height);
    dst_buf_owner = std::move(res.second);
    ref_dst = res.first;
  }

  auto err = metax_crop_resize_rotate_pad(
      im_src, im_dst, sm_rect_i{0, 0, im_src.width, im_src.height}, mcRotation0Degree, pad_t, pad_b,
      pad_l, pad_r, pad_val_u8_.data(), stream);
  CHECK_EQ(err, sm_result_ok);

  if (dst_buf_owner != nullptr) {
    copy_2d(stream, im_dst, ref_dst);
  }

  MX_CHECK(mcStreamSynchronize(stream));
}

}  // namespace Algorithm

namespace Algorithm {

struct SmcvDestroy {
  auto operator()(sm_handle_t handle) const noexcept -> void { sm_destroy_handle(&handle); }
};
using Smcv = std::unique_ptr<sm_handle_body, SmcvDestroy>;

class TrafficLightSMCVMetaX : public ICommonPipeLine {
 public:
  TrafficLightSMCVMetaX(const Argument& argument) : ICommonPipeLine(argument) {
    resize_shape_ = argument.GetRepeatedArgument<int>("resize", {40, 40});
    CHECK_EQ(resize_shape_.size(), 2);

    auto smcv = sm_handle_t();
    {
      auto err = sm_create_handle(
          &smcv,
          R"({"module_name": "CropResizeRotatePad", "device_type": "MetaX", "acc_type": "Base", "use_memory_pool": true})");
      CHECK_EQ(err, sm_result_ok);
    }
    smcv_.reset(smcv);
  }

 public:
  std::string Name() const override { return "TrafficLight(SMCV|MetaX)"; }

  int NumInput() const override { return 2; }

  void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) override {
    CHECK_EQ(static_cast<int>(inputs.size()), NumInput());
    CHECK_EQ(static_cast<int>(outputs.size()), NumOutput());

    auto const im_src = *static_cast<sm_image const*>(inputs[0]);
    // auto const stream = const_cast<void *>(inputs[1]);

    CHECK_NOTNULL(im_src.data[0]);
    CHECK(im_src.format == sm_image_format_nv12);
    constexpr auto metax_nv12_align = 4;
    CHECK(im_src.stride % metax_nv12_align == 0);

    auto rotate_type =
        im_src.width < im_src.height ? sm_rotate_type_clockwise_270 : sm_rotate_type_clockwise_0;
    auto scale_w = width_ / static_cast<float>(resize_shape_[0]);
    auto scale_h = height_ / static_cast<float>(resize_shape_[1]);
    if (rotate_type == sm_rotate_type_clockwise_270) {
      std::swap(scale_w, scale_h);
    }
    auto roi = sm_rect_i();
    roi.w = static_cast<int>(im_src.width * scale_w);
    roi.h = static_cast<int>(im_src.height * scale_h);
    roi.x = (im_src.width - roi.w) / 2;
    roi.y = (im_src.height - roi.h) / 2;

    auto out = sm_image();
    out.width = width_;
    out.height = height_;
    out.stride = out.width;
    out.format = sm_image_format_bgr_p;
    out.channel = 3;
    out.location = sm_data_location_device;
    out.data[0] = static_cast<uint8_t*>(outputs[0]);
    out.data[1] = out.data[0] + out.stride * out.height;
    out.data[2] = out.data[1] + out.stride * out.height;
    auto im_dst_buf = sm_image();
    auto im_dst = out;
    constexpr auto metax_bgr_p_align = 32;
    if (im_dst.stride % metax_bgr_p_align != 0) {
      auto err = sm_create_image(smcv_.get(), im_dst.height, im_dst.width, sm_image_format_bgr_p,
                                 &im_dst_buf);
      CHECK_EQ(err, sm_result_ok);
      im_dst = im_dst_buf;
    }
    auto pad_val = std::array<uint8_t, SMCV_MAX_CHANNEL_NUM>();
    {
      auto err = sm_vision_crop_resize_rotate_pad(smcv_.get(), &im_src, &im_dst, roi,
                                                  sm_inter_type_nearest, rotate_type, 0, 0, 0, 0,
                                                  sm_border_type_constant, pad_val.data());
      CHECK_EQ(err, sm_result_ok);
    }

    if (im_dst_buf.data[0] != nullptr) {
      auto err = sm_copy_image(smcv_.get(), &im_dst, &out);
      CHECK_EQ(err, sm_result_ok);
      sm_destroy_image(smcv_.get(), &im_dst_buf);
    }
  }

 private:
  std::vector<int> resize_shape_;
  Smcv smcv_;
};

REGISTER_PIPELINE_SMCV(TrafficLight, MetaX, MetaXPipeLine);

}  // namespace Algorithm
