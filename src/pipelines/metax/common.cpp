#include "common.hpp"

#include <mxsdk/mxutility.h>

#include <common/log.hpp>

namespace Algorithm {

auto mc_format_from_sm(sm_image_format format) -> mcFormat {
#define SW_CASE(a, b) \
  case a: {           \
    return b;         \
  }
  switch (format) {
    SW_CASE(sm_image_format_bgr_p, mcFormatBGR888Planar)
    SW_CASE(sm_image_format_nv12, mcFormatNV12)
    SW_CASE(sm_image_format_nv21, mcFormatNV21)
    case sm_image_format_gray:
    case sm_image_format_rgb_p:
    case sm_image_format_bgr_888:
    case sm_image_format_rgb_888:
    default: {
      LOG(FATAL) << "Invalid rotate type: " << format;
      return mcFormatNV12;
    }
  }
#undef SW_CASE
}

auto sm_image_data_len(sm_image const& img) -> uint32_t {
  switch (img.format) {
    case sm_image_format_gray:
    case sm_image_format_bgr_888:
    case sm_image_format_rgb_888: {
      return img.stride * img.height;
    }
    case sm_image_format_bgr_p:
    case sm_image_format_rgb_p: {
      return img.stride * img.height * 3;
    }
    case sm_image_format_nv12:
    case sm_image_format_nv21: {
      return img.stride * (img.height / 2 * 3);
    }
    default: {
      LOG(FATAL) << "invalid sm image format";
      return 0;
    }
  }
}

auto new_mc_rectangle(int x, int y, int w, int h) -> mcRectangle {
  auto rect = mcRectangle();
  rect.left = x;
  rect.top = y;
  rect.right = x + w;
  rect.bottom = y + h;
  return rect;
}

auto metax_crop_resize_rotate_pad(sm_image const& src, sm_image& dst, sm_rect_i const& roi,
                                  mcRotation rotate, int pad_t, int pad_b, int pad_l, int pad_r,
                                  uint8_t const* pad_val, mcStream_t stream) -> sm_result {
  auto surf_src = static_cast<Surface>(src);
  auto surf_dst = static_cast<Surface>(dst);

  // crop and resize
  {
    auto param = mcSurfBlitParamDesc();
    param.blend = mcBlendNone;
    param.rotation = rotate;
    auto src_roi = new_mc_rectangle(roi.x, roi.y, roi.w, roi.h);
    param.srcRectangle = &src_roi;
    auto dst_roi =
        new_mc_rectangle(pad_l, pad_t, dst.width - pad_l - pad_r, dst.height - pad_t - pad_b);
    param.dstRectangle = &dst_roi;
    MX_CHECK(mcSurfaceBlitAsync(surf_dst.get(), surf_src.get(), &param, stream));
  }

  // pad
  // rgb_p or bgr_p
  auto param = mcSurfFillParamDesc();
  param.blend = mcBlendNone;
  auto b = +pad_val[0], g = +pad_val[1], r = +pad_val[2];
  param.color.rgba.R = r, param.color.rgba.G = g, param.color.rgba.B = b;
  auto dst_rect = mcRectangle();
  param.dstRectangle = &dst_rect;
  auto set_roi = [&dst_rect](int x, int y, int w, int h) {
    dst_rect = new_mc_rectangle(x, y, w, h);
  };
  if (0 < pad_t) {
    set_roi(0, 0, dst.width, pad_t);
    MX_CHECK(mcSurfaceFillAsync(surf_dst.get(), &param, stream));
  }
  if (0 < pad_l) {
    set_roi(0, pad_t, pad_l, dst.height - pad_t - pad_b);
    MX_CHECK(mcSurfaceFillAsync(surf_dst.get(), &param, stream));
  }
  if (0 < pad_r) {
    set_roi(dst.width - pad_r, pad_t, pad_r, dst.height - pad_t - pad_b);
    MX_CHECK(mcSurfaceFillAsync(surf_dst.get(), &param, stream));
  }
  if (0 < pad_b) {
    set_roi(0, dst.height - pad_b, dst.width, pad_b);
    MX_CHECK(mcSurfaceFillAsync(surf_dst.get(), &param, stream));
  }

  return sm_result_ok;
}

auto SurfaceDestroy::operator()(mcSurfaceObject_t obj) const noexcept -> void {
  MX_CHECK(mcSurfaceDestroy(obj));
}

Surface::Surface(sm_image const& img) {
  auto surf = mcSurfaceObject_t();

  if (img.format == sm_image_format_nv12) {
    auto desc = mcImageDescription();
    desc.width = img.width;
    desc.height = img.height;
    desc.format = mc_format_from_sm(img.format);
    desc.tiling = mcTilingLinear;
    desc.data[0] = img.data[0];
    desc.data[1] = img.data[1];
    desc.stride[0] = img.stride;
    desc.stride[1] = img.stride;
    MX_CHECK(mcSurfaceCreateWithImageDescUnsafe(&surf, &desc));
  } else if (img.format == sm_image_format_bgr_p) {
    auto desc = mcResourceDesc();
    desc.resType = mcResTypeMXSurfWithBuffer;
    desc.res.surfWithBuffer.bufferAddr = img.data[0];
    desc.res.surfWithBuffer.bufferSize = sm_image_data_len(img);
    desc.res.surfWithBuffer.width = img.stride;  // only bgr_p
    desc.res.surfWithBuffer.height = img.height;
    desc.res.surfWithBuffer.format = mc_format_from_sm(img.format);
    desc.res.surfWithBuffer.tiling = mcTilingLinear;
    MX_CHECK(mcSurfaceCreate(&surf, &desc));
  } else {
    LOG(FATAL) << "invalid sm image format: " << img.format;
  }

  this->reset(surf);
}

}  // namespace Algorithm
