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

  Landmark landmark(meta_net_data.data(),
                    static_cast<int>(meta_net_data.size()), argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<VecPolygonF> Gpolygons;
  for (int n = 0; n < loop_count; ++n) {
    if (enable_async) {
      std::vector<std::shared_ptr<cv::Mat>> im_mats;
      for (int b = 0; b < batch_size; ++b) {
        im_mats.push_back(im_mat);
      }
      landmark.Run<const std::vector<std::shared_ptr<cv::Mat>>&,
                   const std::function<void(const std::vector<VecPolygonF>&)>&>(
          im_mats, [&Gpolygons, n,
                    loop_count](const std::vector<VecPolygonF>& polygons) {
            if (n == loop_count - 1) {
              Gpolygons = polygons;
            }
          });
    } else {
      VecBoxF boxes;
      for (int b = 0; b < batch_size; ++b) {
        boxes.emplace_back(0.f, 0.f, static_cast<float>(im_mat->cols),
                           static_cast<float>(im_mat->rows));
      }
      landmark.Run<const cv::Mat&, const VecBoxF&, std::vector<VecPolygonF>&>(
          *im_mat, boxes, Gpolygons);
    }
  }

  wait_for_result(Gpolygons);

  std::string stats;
  landmark.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto im_mat_show = im_mat->clone();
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
