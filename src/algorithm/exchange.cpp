#include "exchange.hpp"

namespace Algorithm {

template <>
void IExchange::AddInput(const std::shared_ptr<cv::Mat>& input) {
  im_mats.push_back(input);
  im_sizes.emplace_back(input->cols, input->rows);
}

#if defined(USE_SMCV)
template <>
void IExchange::AddInput(const std::shared_ptr<sm_image>& input) {
  im_srcs.push_back(input);
  im_sizes.emplace_back(input->width, input->height);
}
#endif

}  // namespace Algorithm
