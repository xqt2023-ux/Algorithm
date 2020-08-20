#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  std::string model_file("models/resnet34_crowd_v2_merged.tronmodel");
  std::string im_file("data/static/crowd.jpg");

  int loop_count = 1;

  tron::MetaNetParam meta_net_param;
  if (!ReadProtoFromBinaryFile(model_file, &meta_net_param)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  meta_net_param.mutable_model_info()->set_method("density");

  Argument arguments;
  arguments.AddSingleArgument<bool>("enable_profiler", true);
  arguments.AddSingleArgument<std::string>("backend_type", "Native");
  arguments.AddSingleArgument<int>("device_id", 0);
  arguments.AddSingleArgument<int>("max_batch_size", 8);

  Map map(meta_net_param, arguments);

  const auto& im_mat = cv::imread(im_file);

  std::vector<cv::Mat> densities;
  for (int n = 0; n < loop_count; ++n) {
    map.Run<const std::vector<cv::Mat>&, std::vector<cv::Mat>&>({im_mat},
                                                                densities);
  }

  std::string stats;
  map.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto density = densities[0];

  double min_val, max_val;
  cv::minMaxLoc(density, &min_val, &max_val, nullptr, nullptr);
  cv::normalize(density, density, max_val, min_val, cv::NORM_MINMAX);
  density.convertTo(density, CV_8UC1, 255);

  cv::Mat im_mat_show;
  cv::resize(im_mat, im_mat_show, cv::Size(density.cols, density.rows));
  std::vector<cv::Mat> im_splits;
  cv::split(im_mat_show, im_splits);
  im_splits[0] += density;
  cv::merge(im_splits, im_mat_show);

  cv::imshow("image", im_mat_show);
  cv::waitKey(0);

  return 0;
}
