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

  Landmark landmark(meta_net_data.data(),
                    static_cast<int>(meta_net_data.size()), argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<VecPolygonF> Gpolygons;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      const std::function<void(const std::vector<VecPolygonF>&)>& callback =
          [&Gpolygons, n,
           loop_count](const std::vector<VecPolygonF>& polygons) {
            if (n == loop_count - 1) {
              Gpolygons = polygons;
            }
          };
      const auto& im_srcs = get_batch_data(im_mat, batch_size);
      landmark.Run(im_srcs, callback);
    } else {
      const auto& im_srcs = get_batch_data(*im_mat, batch_size);
      landmark.Run(im_srcs, Gpolygons);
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
  cv::imwrite("result.jpg", im_mat_show);

  return 0;
}
