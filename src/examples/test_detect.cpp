#include "algorithm/algorithm.hpp"

#include "common/io.hpp"
#include "common/log.hpp"
#include "common/util.hpp"

using namespace Algorithm;

int main(int argc, char const *argv[]) {
  std::string model_file(
      "models/ssd/refinedet_mobilenetv2_face_merged.tronmodel");
  std::string im_file("data/static/demo.png");

  int loop_count = 1;

  tron::MetaNetParam meta_net_param;
  if (!IO::ReadProtoFromBinaryFile(model_file, &meta_net_param)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument arguments;
  arguments.AddSingleArgument<std::string>("backend_type", "Native");
  arguments.AddSingleArgument<int>("device_id", 0);
  arguments.AddSingleArgument<int>("max_batch_size", 8);

  Detect detect(meta_net_param, arguments);

  const auto &im_mat = cv::imread(im_file);

  Profiler profiler;
  std::vector<VecBoxF> Gboxes;
  for (int n = 0; n < loop_count; ++n) {
    profiler.tic("Predict");
    detect.Run<const std::vector<cv::Mat> &, std::vector<VecBoxF> &>({im_mat},
                                                                     Gboxes);
    profiler.toc("Predict");
  }
  LOG(INFO) << profiler.get_stats_str();

  auto im_mat_show = im_mat.clone();
  for (const auto &box : Gboxes[0]) {
    int color_b = (box.label * 100) % 255;
    int color_g = (color_b + 100) % 255;
    int color_r = (color_g + 100) % 255;
    cv::rectangle(im_mat_show, cv::Point2f(box.xmin, box.ymin),
                  cv::Point2f(box.xmax, box.ymax),
                  cv::Scalar(color_b, color_g, color_r), 2);
    LOG(INFO) << "xmin = " << box.xmin << ", ymin = " << box.ymin
              << ", xmax = " << box.xmax << ", ymax = " << box.ymax
              << ", label = " << box.label << ", score = " << box.score;
  }
  cv::imshow("image", im_mat_show);
  cv::waitKey(0);

  return 0;
}
