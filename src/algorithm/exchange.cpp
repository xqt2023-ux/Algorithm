#include "exchange.hpp"

namespace Algorithm {

template <>
void IExchange::AddInput(const std::shared_ptr<cv::Mat>& input) {
  im_mats.push_back(input);
  im_sizes.emplace_back(input->cols, input->rows);
}

template <>
void IExchange::AddInput(
    const std::pair<std::shared_ptr<cv::Mat>, std::shared_ptr<void>>& input) {
  im_mats.push_back(input.first);
  im_data.push_back(input.second);
  im_sizes.emplace_back(input.first->cols, input.first->rows);
}

#if defined(USE_SMCV)
template <>
void IExchange::AddInput(const std::shared_ptr<sm_image>& input) {
  im_srcs.push_back(input);
  im_sizes.emplace_back(input->width, input->height);
}
#endif

}  // namespace Algorithm
