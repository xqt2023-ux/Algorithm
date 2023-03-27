#include "misc.hpp"

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  const auto& options = parse_options(argc, argv);

  const auto& im_file = options["im_file"].as<std::string>();
  const auto& loop_count = options["loop_count"].as<int>();
  const auto& batch_size = options["batch_size"].as<int>();
  const auto& run_async = options["run_async"].as<bool>();

  const auto& meta_net_data = load_model(options);
  auto argument = get_common_argument(options);

  Map map(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<cv::Mat> densities;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      const std::function<void(const std::vector<cv::Mat>&)>& callback =
          [&densities, n, loop_count](const std::vector<cv::Mat>& maps) {
            if (n == loop_count - 1) {
              densities = maps;
            }
          };
      const auto& im_srcs = get_batch_data(im_mat, batch_size);
      map.Run(im_srcs, callback);
    } else {
      const auto& im_srcs = get_batch_data(*im_mat, batch_size);
      map.Run(im_srcs, densities);
    }
  }

  wait_for_result(densities);

  std::string stats;
  map.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto density = densities[0];

  double min_val, max_val;
  cv::minMaxLoc(density, &min_val, &max_val, nullptr, nullptr);
  cv::normalize(density, density, max_val, min_val, cv::NORM_MINMAX);
  density.convertTo(density, CV_8UC1, 255);

  cv::Mat im_mat_show;
  cv::resize(*im_mat, im_mat_show, cv::Size(density.cols, density.rows));
  std::vector<cv::Mat> im_splits;
  cv::split(im_mat_show, im_splits);
  im_splits[0] += density;
  cv::merge(im_splits, im_mat_show);

  cv::imwrite("result.jpg", im_mat_show);

  return 0;
}
