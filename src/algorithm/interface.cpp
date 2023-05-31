#include "interface.hpp"

namespace Algorithm {

template <>
cv::Mat shallow_crop(const cv::Mat& src, const RectI& roi) {
  return src(cv::Rect(roi.x, roi.y, roi.w, roi.h));
}

#if defined(USE_SMCV)

template <>
sm_image shallow_crop(const sm_image& src, const RectI& roi) {
  CHECK_GE(roi.x, 0);
  CHECK_GE(roi.y, 0);
  CHECK_LE(roi.x + roi.w, src.width);
  CHECK_LE(roi.y + roi.h, src.height);

  sm_image dst{};

  dst.channel = src.channel, dst.height = roi.h, dst.width = roi.w;
  dst.stride = src.stride, dst.format = src.format;

  if (src.format == sm_image_format_bgr_888 || src.format == sm_image_format_rgb_888) {
    dst.data[0] = src.data[0] + roi.y * src.stride + roi.x * src.channel;
  } else if (src.format == sm_image_format_gray || src.format == sm_image_format_bgr_p ||
             src.format == sm_image_format_rgb_p) {
    for (int c = 0; c < src.channel; ++c) {
      dst.data[c] = src.data[c] + roi.y * src.stride + roi.x;
    }
  } else if (src.format == sm_image_format_nv12 || src.format == sm_image_format_nv21) {
    dst.height -= dst.height % 2, dst.width -= dst.width % 2;
    int x = roi.x - roi.x % 2, y = roi.y - roi.y % 2;
    dst.data[0] = src.data[0] + y * src.stride + x;
    dst.data[1] = src.data[1] + y / 2 * src.stride + x;
  }

  return dst;
}

#endif

}  // namespace Algorithm

namespace Algorithm {

std::shared_ptr<IPipeLine> CreatePipeLine(const std::string& pipeline_type,
                                          const Argument& argument) {
  auto pipeline = std::shared_ptr<IPipeLine>(PipeLineRegistry()->Create(pipeline_type, argument));
  CHECK_NOTNULL(pipeline) << "PipeLine: " << pipeline_type
                          << " is not registered, currently registered nodes: "
                          << Util::format_vector(PipeLineRegistry()->Keys(), ", ", "[", "]");
  return pipeline;
}

ALGORITHM_DEFINE_REGISTRY(PipeLineRegistry, IPipeLine, const Argument&);

}  // namespace Algorithm

namespace Algorithm {

std::shared_ptr<IMethod> CreateMethod(const std::string& module_name,
                                      const tron::MetaNetParam& meta_net_param,
                                      const Argument& argument) {
  tron::MetaNetParam _meta_net_param;
  int net_id = argument.GetSingleArgument<int>("net_id", -1);
  if (net_id >= 0) {
    CHECK_LT(net_id, meta_net_param.network_size());
    const auto& method = argument.GetSingleArgument<std::string>("method", "");
    CHECK(!method.empty());
    _meta_net_param.add_network()->CopyFrom(meta_net_param.network(net_id));
    _meta_net_param.mutable_model_info()->set_method(method);
  } else {
    _meta_net_param = meta_net_param;
  }
  const auto& method_name = _meta_net_param.model_info().method();
  const auto& method_type = module_name + "(" + method_name + ")";
  auto method =
      std::shared_ptr<IMethod>(MethodRegistry()->Create(method_type, _meta_net_param, argument));
  CHECK_NOTNULL(method) << "Method: " << method_type
                        << " is not registered, currently registered methods: "
                        << Util::format_vector(MethodRegistry()->Keys(), ", ", "[", "]");
  return method;
}

ALGORITHM_DEFINE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam&, const Argument&);

}  // namespace Algorithm
