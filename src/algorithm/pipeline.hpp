#ifndef SRC_ALGORITHM_PIPELINE_HPP_
#define SRC_ALGORITHM_PIPELINE_HPP_

#include "algorithm.hpp"

#include "common/log.hpp"
#include "common/registry.hpp"

namespace Algorithm {

class IResizePipeLine : public IPipeLine {
 public:
  explicit IResizePipeLine(const Argument& argument) {
    const auto& in_shape = argument.GetRepeatedArgument<int>("in_shape");
    height_ = in_shape[2], width_ = in_shape[3];
    is_bgr_ = argument.GetSingleArgument<bool>("is_bgr", true);
    keep_ratio_ = argument.GetSingleArgument<bool>("keep_ratio", false);
    align_center_ = argument.GetSingleArgument<bool>("align_center", true);
    left_alignment_ = argument.GetSingleArgument<int>("left_alignment", 1);
    padding_value_ = argument.GetRepeatedArgument<float>("padding_value", {0, 0, 0});
    in_format_ = argument.GetSingleArgument<std::string>("in_format", "");
    CHECK(!in_format_.empty());
    to_float_ = argument.GetSingleArgument<bool>("to_float", true);
  }

  int NumOutput() const override { return 1; }

 protected:
  int height_, width_, left_alignment_;
  bool is_bgr_, keep_ratio_, align_center_, to_float_;
  std::string in_format_;
  VecFloat padding_value_;
};

using PipeLineCreator = std::function<std::shared_ptr<IPipeLine>()>;

std::shared_ptr<IPipeLine> CreatePipeLine(const Argument& argument, std::string pipeline_type = {});

ALGORITHM_DECLARE_REGISTRY(PipeLineRegistry, IPipeLine, const Argument&);

#define REGISTER_PIPELINE(name, ...) ALGORITHM_REGISTER_CLASS(PipeLineRegistry, name, __VA_ARGS__)

// clang-format off

#define REGISTER_PIPELINE_OPENCV(name, device, ...) \
  REGISTER_PIPELINE(name(OpenCV|device), __VA_ARGS__)
#define REGISTER_PIPELINE_SMCV(name, device, ...) \
  REGISTER_PIPELINE(name(SMCV|device), __VA_ARGS__)

// clang-format on

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PIPELINE_HPP_
