#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

#include "misc.hpp"

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  const auto& options = parse_options(argc, argv);

  const auto& model_file = options["model_file"].as<std::string>();
  const auto& im_file = options["im_file"].as<std::string>();
  const auto& net_id = options["net_id"].as<int>();
  const auto& method = options["method"].as<std::string>();
  const auto& loop_count = options["loop_count"].as<int>();
  const auto& batch_size = options["batch_size"].as<int>();
  const auto& enable_async = options["enable_async"].as<bool>();

  std::vector<char> meta_net_data;
  if (!ReadBinaryFile(model_file, &meta_net_data)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument argument;
  argument.AddSingleArgument<bool>("enable_profiler", true);
  argument.AddSingleArgument<bool>("enable_async", enable_async);
  argument.AddSingleArgument<int>("net_id", net_id);
  argument.AddSingleArgument<std::string>("method", method);
  argument.AddSingleArgument<std::string>("backend_type", "Native");
  argument.AddSingleArgument<int>("device_id", 0);
  argument.AddSingleArgument<int>("max_batch_size", 8);
  argument.AddSingleArgument<int>("max_pipeline_thread", 4);

  Map map(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<cv::Mat> densities;
  for (int n = 0; n < loop_count; ++n) {
    if (enable_async) {
      std::vector<std::shared_ptr<cv::Mat>> im_mats;
      for (int b = 0; b < batch_size; ++b) {
        im_mats.push_back(im_mat);
      }
      map.Run<const std::vector<std::shared_ptr<cv::Mat>>&,
              const std::function<void(const std::vector<cv::Mat>&)>&>(
          im_mats,
          [&densities, n, loop_count](const std::vector<cv::Mat>& maps) {
            if (n == loop_count - 1) {
              densities = maps;
            }
          });
    } else {
      VecBoxF boxes;
      for (int b = 0; b < batch_size; ++b) {
        boxes.emplace_back(0.f, 0.f, static_cast<float>(im_mat->cols),
                           static_cast<float>(im_mat->rows));
      }
      map.Run<const cv::Mat&, const VecBoxF&, std::vector<cv::Mat>&>(
          *im_mat, boxes, densities);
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

  cv::imshow("image", im_mat_show);
  cv::waitKey(0);

  return 0;
}
