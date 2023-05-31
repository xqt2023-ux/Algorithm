#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(HoiModule);

TEMPLATE_HOI_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>&, std::vector<VecRelF>&);

TEMPLATE_HOI_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&, const CallbackFunc&);

}  // namespace Algorithm
