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

  Detect detect(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
                argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<VecBoxF> Gboxes;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      const std::function<void(const std::vector<VecBoxF>&)>& callback =
          [&Gboxes, n, loop_count](const std::vector<VecBoxF>& boxes) {
            if (n == loop_count - 1) {
              Gboxes = boxes;
            }
          };
      const auto& im_srcs = get_batch_data(im_mat, batch_size);
      detect.Run(im_srcs, callback);
    } else {
      const auto& im_srcs = get_batch_data(*im_mat, batch_size);
      detect.Run(im_srcs, Gboxes);
    }
  }

  wait_for_result(Gboxes);

  std::string stats;
  detect.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto im_mat_show = im_mat->clone();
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
  cv::imwrite("result.jpg", im_mat_show);

  return 0;
}
