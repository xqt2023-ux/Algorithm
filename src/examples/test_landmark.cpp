#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

#include <opencv2/opencv.hpp>

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  std::string model_file("models/ssd/vehicle_plate_v11_merged.tronmodel");
  std::string im_file("data/static/new_plate_1.jpg");

  int loop_count = 1, batch_size = 1;

  std::vector<char> meta_net_data;
  if (!ReadBinaryFile(model_file, &meta_net_data)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument argument;
  argument.AddSingleArgument<bool>("enable_profiler", true);
  argument.AddSingleArgument<int>("net_id", 0);
  argument.AddSingleArgument<std::string>("method", "east");
  argument.AddSingleArgument<std::string>("backend_type", "Native");
  argument.AddSingleArgument<int>("device_id", 0);
  argument.AddSingleArgument<int>("max_batch_size", 8);

  Landmark landmark(meta_net_data.data(),
                    static_cast<int>(meta_net_data.size()), argument);

  const auto& im_mat = cv::imread(im_file);

  std::vector<VecPolygonF> Gpolygons;
  for (int n = 0; n < loop_count; ++n) {
    VecBoxF boxes;
    for (int b = 0; b < batch_size; ++b) {
      boxes.emplace_back(0.f, 0.f, static_cast<float>(im_mat.cols),
                         static_cast<float>(im_mat.rows));
    }

    landmark.Run<const cv::Mat&, const VecBoxF&, std::vector<VecPolygonF>&>(
        im_mat, boxes, Gpolygons);
  }

  std::string stats;
  landmark.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto im_mat_show = im_mat.clone();
  for (const auto& polygon : Gpolygons[0]) {
    int color_b = (polygon.label * 100) % 255;
    int color_g = (color_b + 100) % 255;
    int color_r = (color_g + 100) % 255;
    std::vector<cv::Point> points;
    for (const auto& point : polygon.points) {
      points.emplace_back(static_cast<int>(point.x), static_cast<int>(point.y));
    }
    cv::polylines(im_mat_show, {points}, true,
                  cv::Scalar(color_b, color_g, color_r), 2);
  }
  cv::imshow("image", im_mat_show);
  cv::waitKey(0);

  return 0;
}
