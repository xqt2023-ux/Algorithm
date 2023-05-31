#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(MapModule);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const cv::Mat&, const VecBoxF&, std::vector<cv::Mat>&);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>&, std::vector<cv::Mat>&);

TEMPLATE_MAP_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<cv::Mat>>&, const CallbackFunc&);

}  // namespace Algorithm
