#ifndef SRC_EXAMPLES_MISC_HPP_
#define SRC_EXAMPLES_MISC_HPP_

#include "cxxopts.hpp"

#include <opencv2/opencv.hpp>

namespace Algorithm {

inline cxxopts::ParseResult parse_options(int argc, char const* argv[]) {
  auto options = cxxopts::Options(argv[0]);

  options.add_options("common")("model_file", "",
                                cxxopts::value<std::string>())(
      "im_file", "", cxxopts::value<std::string>())(
      "net_id", "", cxxopts::value<int>()->default_value("-1"))(
      "method", "", cxxopts::value<std::string>()->default_value(""))(
      "loop_count", "", cxxopts::value<int>()->default_value("1"))(
      "batch_size", "", cxxopts::value<int>()->default_value("1"));

  return options.parse(argc, argv);
}

}  // namespace Algorithm

#endif  // SRC_EXAMPLES_MISC_HPP_
