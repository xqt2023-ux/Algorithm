#ifndef SRC_PIPELINES_CANN_COMMON_HPP_
#define SRC_PIPELINES_CANN_COMMON_HPP_

#include "algorithm/interface.hpp"

#define ENABLE_DVPP_INTERFACE
#include "acl/acl.h"
#include "acl/dvpp/hi_dvpp.h"
#include "acl/ops/acl_dvpp.h"

namespace Algorithm {

#define CANN_CHECK(func)                                                          \
  do {                                                                            \
    aclError __ret = func;                                                        \
    CHECK_EQ(__ret, ACL_SUCCESS) << #func << " failed: " << aclGetRecentErrMsg(); \
  } while (0)

#define CANN_DVPP_CREATE(Type, ...)                                                         \
  std::shared_ptr<acldvpp##Type>(acldvppCreate##Type(__VA_ARGS__), [](acldvpp##Type* ptr) { \
    if (ptr != nullptr) {                                                                   \
      CANN_CHECK(acldvppDestroy##Type(ptr));                                                \
    }                                                                                       \
  })

inline bool sm_image_to_dvpp_pic_desc(const sm_image& src, acldvppPicDesc* dst) {
  acldvppSetPicDescData(dst, src.data[0]);
  acldvppSetPicDescWidth(dst, src.width);
  acldvppSetPicDescHeight(dst, src.height);
  // min: 32, max: 4096 * 4, align: 16
  acldvppSetPicDescWidthStride(dst, src.stride);
  // min: 6, max: 4096, align: 2
  acldvppSetPicDescHeightStride(dst, src.height);
  if (src.format == sm_image_format_bgr_888) {
    acldvppSetPicDescSize(dst, src.height * src.stride);
    acldvppSetPicDescFormat(dst, PIXEL_FORMAT_BGR_888);
  } else if (src.format == sm_image_format_rgb_888) {
    acldvppSetPicDescSize(dst, src.height * src.stride);
    acldvppSetPicDescFormat(dst, PIXEL_FORMAT_RGB_888);
  } else if (src.format == sm_image_format_nv12) {
    acldvppSetPicDescSize(dst, src.height * src.stride * 3 / 2);
    acldvppSetPicDescFormat(dst, PIXEL_FORMAT_YUV_SEMIPLANAR_420);
  } else if (src.format == sm_image_format_nv21) {
    acldvppSetPicDescSize(dst, src.height * src.stride * 3 / 2);
    acldvppSetPicDescFormat(dst, PIXEL_FORMAT_YVU_SEMIPLANAR_420);
  } else {
    return false;
  }
  return true;
}

inline bool sm_image_to_mpi_pic_info(const sm_image& src, hi_vpc_pic_info* dst) {
  dst->picture_address = src.data[0];
  dst->picture_width = src.width;
  dst->picture_height = src.height;
  // min: 32, max: 4096 * 4, align: 16
  dst->picture_width_stride = src.stride;
  // min: 6, max: 4096 * 4, align: 2
  dst->picture_height_stride = src.height;
  if (src.format == sm_image_format_bgr_888) {
    dst->picture_buffer_size = src.height * src.stride;
    dst->picture_format = HI_PIXEL_FORMAT_BGR_888;
  } else if (src.format == sm_image_format_rgb_888) {
    dst->picture_buffer_size = src.height * src.stride;
    dst->picture_format = HI_PIXEL_FORMAT_RGB_888;
  } else if (src.format == sm_image_format_nv12) {
    dst->picture_buffer_size = src.height * src.stride * 3 / 2;
    dst->picture_format = HI_PIXEL_FORMAT_YUV_SEMIPLANAR_420;
  } else if (src.format == sm_image_format_nv21) {
    dst->picture_buffer_size = src.height * src.stride * 3 / 2;
    dst->picture_format = HI_PIXEL_FORMAT_YVU_SEMIPLANAR_420;
  } else {
    return false;
  }
  return true;
}

}  // namespace Algorithm

#endif  // SRC_PIPELINES_CANN_COMMON_HPP_
