#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

#include <opencv2/opencv.hpp>

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  std::string model_file(
      "models/ssd/refinedet_mobilenetv2_face_merged.tronmodel");
  std::string im_file("data/static/demo.png");

  int loop_count = 1;

  std::vector<char> meta_net_data;
  if (!ReadBinaryFile(model_file, &meta_net_data)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument argument;
  argument.AddSingleArgument<bool>("enable_profiler", true);
  argument.AddSingleArgument<std::string>("backend_type", "Native");
  argument.AddSingleArgument<int>("device_id", 0);
  argument.AddSingleArgument<int>("max_batch_size", 8);

  Detect detect(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
                argument);

  const auto& im_mat = cv::imread(im_file);

  std::vector<VecBoxF> Gboxes;
  for (int n = 0; n < loop_count; ++n) {
    detect.Run<const std::vector<cv::Mat>&, std::vector<VecBoxF>&>({im_mat},
                                                                   Gboxes);
  }

  std::string stats;
  detect.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto im_mat_show = im_mat.clone();
  for (const auto& box : Gboxes[0]) {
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
