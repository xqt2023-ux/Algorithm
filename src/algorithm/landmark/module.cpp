#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(LandmarkModule);

TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(const cv::Mat&, const VecBoxF&, std::vector<VecPolygonF>&);

TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>&, std::vector<VecPolygonF>&);

TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&,
                                      const CallbackFunc&);

#if defined(USE_SMCV)

TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(const sm_image&, const VecBoxF&, std::vector<VecPolygonF>&);

TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<sm_image>&, std::vector<VecPolygonF>&);

TEMPLATE_LANDMARK_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>&,
                                      const CallbackFunc&);

#endif

}  // namespace Algorithm
