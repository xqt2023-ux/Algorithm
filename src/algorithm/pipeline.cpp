#include "pipeline.hpp"

#include "common/util.hpp"

namespace Algorithm {

std::shared_ptr<IPipeLine> CreatePipeLine(const Argument& argument, std::string pipeline_type) {
  if (pipeline_type.empty()) {
#if defined(USE_SMCV)
    pipeline_type = "Resize(SMCV|CPU)";
#else
    pipeline_type = "Resize(OpenCV|CPU)";
#endif
    pipeline_type = argument.GetSingleArgument<std::string>("pipeline_type", pipeline_type);
  }
  auto pipeline = std::shared_ptr<IPipeLine>(PipeLineRegistry()->Create(pipeline_type, argument));
  CHECK_NOTNULL(pipeline) << "PipeLine: " << pipeline_type
                          << " is not registered, currently registered pipelines: "
                          << Util::format_vector(PipeLineRegistry()->Keys(), ", ", "[", "]");
  return pipeline;
}

ALGORITHM_DEFINE_REGISTRY(PipeLineRegistry, IPipeLine, const Argument&);

}  // namespace Algorithm
