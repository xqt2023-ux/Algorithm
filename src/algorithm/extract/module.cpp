#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(ExtractModule);

TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(const cv::Mat&, const VecBoxF&,
                                     std::vector<std::map<std::string, VecFloat>>&,
                                     std::vector<std::map<std::string, VecInt>>&);

TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>&,
                                     std::vector<std::map<std::string, VecFloat>>&,
                                     std::vector<std::map<std::string, VecInt>>&);

TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&,
                                     const CallbackFunc&);

#if defined(USE_SMCV)

TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(const sm_image&, const VecBoxF&,
                                     std::vector<std::map<std::string, VecFloat>>&,
                                     std::vector<std::map<std::string, VecInt>>&);

TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                                     std::vector<std::map<std::string, VecFloat>>&,
                                     std::vector<std::map<std::string, VecInt>>&);

TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>&,
                                     const CallbackFunc&);

#endif

}  // namespace Algorithm
