#ifndef SRC_ALGORITHM_EXCHANGE_HPP_
#define SRC_ALGORITHM_EXCHANGE_HPP_

#include "algorithm.hpp"

#include "common/util.hpp"

#if defined(USE_SMCV)
#include "smcv/smcv.hpp"
#endif

#include <opencv2/opencv.hpp>

namespace Algorithm {

struct IExchange {
  virtual ~IExchange() = default;

  template <typename T>
  void AddInput(const T& input);

  int batch_size = 0, num_input = 0;
  VecSizeI im_sizes;
  std::vector<std::shared_ptr<cv::Mat>> im_mats;
  std::vector<std::shared_ptr<void>> im_data;
#if defined(USE_SMCV)
  std::vector<std::shared_ptr<sm_image>> im_srcs;
#endif
  std::map<std::string, std::shared_ptr<void>> in_data_map;
  std::map<std::string, VecFloat> out_data_map;
  std::map<std::string, VecInt> in_shape_map, out_shape_map;
  std::shared_ptr<Profiler> profiler = nullptr;
};

using iexchange_sp = std::shared_ptr<IExchange>;

template <typename F>
struct ICallbackExchange : public IExchange {
  F callback_func;
};

template <typename F, typename T>
struct IMethodExchange : public ICallbackExchange<F> {
  explicit IMethodExchange(
      const std::shared_ptr<ICallbackExchange<F>>& exchange) {
    static_cast<ICallbackExchange<F>&>(*this) = *exchange;
  }

  std::vector<T> results;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXCHANGE_HPP_
