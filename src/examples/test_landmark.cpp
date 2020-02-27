#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

using namespace Algorithm;

int main(int argc, char const *argv[]) {
  std::string model_file("models/ssd/vehicle_plate_v10_merged.tronmodel");
  std::string im_file("data/static/new_plate_1.jpg");

  int loop_count = 1, batch_size = 1;

  tron::MetaNetParam _meta_net_param, meta_net_param;
  if (!ReadProtoFromBinaryFile(model_file, &_meta_net_param)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  meta_net_param.add_network()->CopyFrom(_meta_net_param.network(0));
  meta_net_param.mutable_model_info()->set_method("east");

  Argument arguments;
  arguments.AddSingleArgument<bool>("enable_profiler", true);
  arguments.AddSingleArgument<std::string>("backend_type", "Native");
  arguments.AddSingleArgument<int>("device_id", 0);
  arguments.AddSingleArgument<int>("max_batch_size", 8);

  Landmark landmark(meta_net_param, arguments);

  const auto &im_mat = cv::imread(im_file);

  std::vector<VecPolygonF> Gpolygons;
  for (int n = 0; n < loop_count; ++n) {
    VecBoxF boxes;
    for (int b = 0; b < batch_size; ++b) {
      boxes.push_back(BoxF(100, 100, im_mat.cols, im_mat.rows));
    }

    landmark.Run<const cv::Mat &, const VecBoxF &, std::vector<VecPolygonF> &>(
        im_mat, boxes, Gpolygons);
  }

  std::string stats;
  landmark.Run<const std::string &, std::string &>("GetStats", stats);
  LOG(INFO) << stats;

  auto im_mat_show = im_mat.clone();
  for (const auto &polygon : Gpolygons[0]) {
    int color_b = (polygon.label * 100) % 255;
    int color_g = (color_b + 100) % 255;
    int color_r = (color_g + 100) % 255;
    std::vector<cv::Point> points;
    for (const auto &point : polygon.points) {
      points.emplace_back(point.x, point.y);
    }
    cv::polylines(im_mat_show, {points}, true,
                  cv::Scalar(color_b, color_g, color_r), 2);
  }
  cv::imshow("image", im_mat_show);
  cv::waitKey(0);

  return 0;
}
