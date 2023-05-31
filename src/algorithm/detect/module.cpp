#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(DetectModule);

TEMPLATE_DETECT_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>&, std::vector<VecBoxF>&);

TEMPLATE_DETECT_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&,
                                    const CallbackFunc&);

#if defined(USE_SMCV)

TEMPLATE_DETECT_MODULE_RUN_FUNCTION(const std::vector<sm_image>&, std::vector<VecBoxF>&);

TEMPLATE_DETECT_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>&,
                                    const CallbackFunc&);

#endif

}  // namespace Algorithm
