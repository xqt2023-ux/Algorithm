#ifndef SRC_EXAMPLES_MISC_HPP_
#define SRC_EXAMPLES_MISC_HPP_

#include "algorithm/interface.hpp"

#include "common/log.hpp"
#include "common/util.hpp"

#include "cxxopts.hpp"

#include <opencv2/opencv.hpp>

#include <thread>

namespace Algorithm {

inline cxxopts::ParseResult parse_options(int argc, char const* argv[]) {
  cxxopts::Options options(argv[0]);

  options.add_options("common")("model_file", "",
                                cxxopts::value<std::string>())(
      "im_file", "", cxxopts::value<std::string>())(
      "net_id", "", cxxopts::value<int>()->default_value("-1"))(
      "method", "", cxxopts::value<std::string>()->default_value(""))(
      "backend_type", "",
      cxxopts::value<std::string>()->default_value("Native"))(
      "device_id", "", cxxopts::value<int>()->default_value("0"))(
      "max_batch_size", "", cxxopts::value<int>()->default_value("-1"))(
      "batch_size", "", cxxopts::value<int>()->default_value("1"))(
      "loop_count", "", cxxopts::value<int>()->default_value("1"))(
      "use_fp16", "", cxxopts::value<bool>()->default_value("false"))(
      "enable_profiler", "", cxxopts::value<bool>()->default_value("true"))(
      "cache_engine", "", cxxopts::value<bool>()->default_value("false"))(
      "cache_engine_dir", "",
      cxxopts::value<std::string>()->default_value("/tmp"))(
      "run_async", "", cxxopts::value<bool>()->default_value("false"));

  return options.parse(argc, argv);
}

inline std::vector<char> load_model(const cxxopts::ParseResult& options) {
  const auto& model_file = options["model_file"].as<std::string>();

  std::vector<char> meta_net_data;
  LOG_IF(FATAL, !ReadBinaryFile(model_file, &meta_net_data))
      << "Load model " << model_file << " error";

  return meta_net_data;
}

inline Argument get_common_argument(const cxxopts::ParseResult& options) {
  const auto& max_batch_size = options["max_batch_size"].as<int>();

  Argument argument;
  argument.AddSingleArgument<int>("net_id", options["net_id"].as<int>());
  argument.AddSingleArgument<std::string>("method",
                                          options["method"].as<std::string>());
  argument.AddSingleArgument<std::string>(
      "backend_type", options["backend_type"].as<std::string>());
  argument.AddSingleArgument<int>("device_id", options["device_id"].as<int>());
  argument.AddSingleArgument<int>(
      "max_batch_size",
      max_batch_size > 0 ? max_batch_size : options["batch_size"].as<int>());
  argument.AddSingleArgument<bool>("use_fp16", options["use_fp16"].as<bool>());
  argument.AddSingleArgument<bool>("enable_profiler",
                                   options["enable_profiler"].as<bool>());
  argument.AddSingleArgument<bool>("cache_engine",
                                   options["cache_engine"].as<bool>());
  argument.AddSingleArgument<std::string>(
      "cache_engine_dir", options["cache_engine_dir"].as<std::string>());
  argument.AddSingleArgument<int>("max_pipeline_thread", 1);

  return argument;
}

template <typename T>
std::vector<T> get_batch_data(const T& src, int batch_size) {
  std::vector<T> batch_srcs;
  for (int b = 0; b < batch_size; ++b) {
    batch_srcs.push_back(src);
  }
  return batch_srcs;
}

template <typename T>
void wait_for_result(std::vector<T>& results) {
  while (results.empty()) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

#if defined(USE_SMCV)

inline std::shared_ptr<sm_image> cv_mat_to_sm_image(
    const cxxopts::ParseResult& options, const std::shared_ptr<cv::Mat>& src,
    sm_image_format image_format = sm_image_format_bgr_888) {
  std::string config_extra_str;
  if (options["backend_type"].as<std::string>() == "CANN") {
    config_extra_str = R"("device_type": "NPU")";
  }

  static AutoSMCV auto_smcv(R"({"module_name": "Resize"})", config_extra_str);

  auto dst = auto_smcv.MakeSMImage(src->rows, src->cols, image_format);

  if (image_format == sm_image_format_bgr_888) {
    for (int h = 0; h < dst->height; ++h) {
      std::memcpy(dst->data[0] + h * dst->stride, src->ptr<uchar>(h),
                  3 * dst->width);
    }
  } else if (image_format == sm_image_format_nv12) {
    cv::Mat src_nv12;
    cv::cvtColor(*src, src_nv12, cv::COLOR_BGR2YUV_IYUV);
    cv::merge(
        std::vector<cv::Mat>{
            src_nv12.rowRange(src->rows, src->rows * 5 / 4).clone(),
            src_nv12.rowRange(src->rows * 5 / 4, src->rows * 3 / 2).clone()},
        cv::Mat(src->rows / 4, src->cols, CV_8UC2,
                src_nv12.data + src->rows * src_nv12.step));

    for (int h = 0; h < dst->height; ++h) {
      std::memcpy(dst->data[0] + h * dst->stride, src_nv12.ptr<uchar>(h),
                  dst->width);
    }
    for (int h = 0; h < dst->height / 2; ++h) {
      std::memcpy(dst->data[1] + h * dst->stride,
                  src_nv12.ptr<uchar>(dst->height + h), dst->width);
    }
  }

  return dst;
}

#endif

}  // namespace Algorithm

#endif  // SRC_EXAMPLES_MISC_HPP_
