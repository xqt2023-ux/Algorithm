#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(OCRModule);

TEMPLATE_OCR_MODULE_RUN_FUNCTION(const cv::Mat&, const VecBoxF&, VecString&, std::vector<VecFloat>&,
                                 std::vector<std::map<std::string, VecFloat>>&);

TEMPLATE_OCR_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats, VecString&,
                                 std::vector<VecFloat>&,
                                 std::vector<std::map<std::string, VecFloat>>&);

TEMPLATE_OCR_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&, const CallbackFunc&);

#if defined(USE_SMCV)

TEMPLATE_OCR_MODULE_RUN_FUNCTION(const sm_image&, const VecBoxF&, VecString&,
                                 std::vector<VecFloat>&,
                                 std::vector<std::map<std::string, VecFloat>>&);

TEMPLATE_OCR_MODULE_RUN_FUNCTION(const std::vector<sm_image>&, VecString&, std::vector<VecFloat>&,
                                 std::vector<std::map<std::string, VecFloat>>&);

TEMPLATE_OCR_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<sm_image>>&,
                                 const CallbackFunc&);

#endif

}  // namespace Algorithm
