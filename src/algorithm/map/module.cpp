#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(MapModule);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const cv::Mat&, const VecBoxF&, std::vector<cv::Mat>&);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>&, std::vector<cv::Mat>&);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&, const CallbackFunc&);

#if defined(USE_SMCV)

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const sm_image&, const VecBoxF&, std::vector<cv::Mat>&);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const std::vector<sm_image>&, std::vector<cv::Mat>&);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>&,
                                 const CallbackFunc&);

#endif

}  // namespace Algorithm
