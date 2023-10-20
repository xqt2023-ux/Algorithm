#ifndef SRC_PIPELINES_METAX_COMMON_H_
#define SRC_PIPELINES_METAX_COMMON_H_

#include <memory>

#include <mxsdk/mx.h>
#include <smcv/smcv.h>

#include <algorithm/allocator.hpp>

#define MX_CHECK(func)                                                       \
  do {                                                                       \
    mcError_t err = func;                                                    \
    CHECK_EQ(err, mcSuccess) << #func << " failed: " << mcGetErrorName(err); \
  } while (0)

namespace Algorithm {

auto mc_format_from_sm(sm_image_format format) -> mcFormat;
auto sm_image_data_len(sm_image const& img) -> uint32_t;
auto new_mc_rectangle(int x, int y, int w, int h) -> mcRectangle;

auto metax_crop_resize_rotate_pad(sm_image const& src, sm_image& dst, sm_rect_i const& roi,
                                  mcRotation rotate, int pad_t, int pad_b, int pad_l, int pad_r,
                                  uint8_t const* pad_val, mcStream_t stream) -> sm_result;

struct SurfaceDestroy {
  auto operator()(mcSurfaceObject_t obj) const noexcept -> void;
};

class Surface : public std::unique_ptr<__mc_surface, SurfaceDestroy> {
 public:
  explicit Surface(sm_image const& img);
};

auto metax_create_memory_pool() -> std::unique_ptr<MemoryPool>;

}  // namespace Algorithm

#endif  // ifndef SRC_PIPELINES_METAX_COMMON_H_
