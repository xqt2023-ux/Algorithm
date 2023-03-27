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

  Hoi hoi(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<VecRelF> Grels;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      const std::function<void(const std::vector<VecRelF>&)>& callback =
          [&Grels, n, loop_count](const std::vector<VecRelF>& rels) {
            if (n == loop_count - 1) {
              Grels = rels;
            }
          };
      const auto& im_srcs = get_batch_data(im_mat, batch_size);
      hoi.Run(im_srcs, callback);
    } else {
      const auto& im_srcs = get_batch_data(*im_mat, batch_size);
      hoi.Run(im_srcs, Grels);
    }
  }

  wait_for_result(Grels);

  std::string stats;
  hoi.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  auto im_mat_show = im_mat->clone();
  for (const auto& rel : Grels[0]) {
    int color_b_obj = (rel.box_obj.label * 100) % 255;
    int color_g_obj = (color_b_obj + 100) % 255;
    int color_r_obj = (color_g_obj + 100) % 255;

    int color_b_sub = (rel.box_sub.label * 100) % 255;
    int color_g_sub = (color_b_sub + 100) % 255;
    int color_r_sub = (color_g_sub + 100) % 255;

    int obj_x = static_cast<int>((rel.box_obj.xmin + rel.box_obj.xmax) / 2.f);
    int obj_y = static_cast<int>((rel.box_obj.ymin + rel.box_obj.ymax) / 2.f);

    int sub_x = static_cast<int>((rel.box_sub.xmin + rel.box_sub.xmax) / 2.f);
    int sub_y = static_cast<int>((rel.box_sub.ymin + rel.box_sub.ymax) / 2.f);

    int rel_x = (obj_x + sub_x) / 2;
    int rel_y = (obj_y + sub_y) / 2;

    VecString hoi_name = {"smoke", "call", "phone", "read", "computer"};

    cv::putText(im_mat_show, hoi_name[rel.label], cv::Point2i(rel_x, rel_y), 1,
                1, cv::Scalar(0, 255, 0));

    cv::line(im_mat_show, cv::Point2i(obj_x, obj_y), cv::Point2i(sub_x, sub_y),
             cv::Scalar(0, 0, 255), 2);

    cv::rectangle(im_mat_show, cv::Point2f(rel.box_obj.xmin, rel.box_obj.ymin),
                  cv::Point2f(rel.box_obj.xmax, rel.box_obj.ymax),
                  cv::Scalar(color_b_obj, color_g_obj, color_r_obj), 2);

    cv::rectangle(im_mat_show, cv::Point2f(rel.box_sub.xmin, rel.box_sub.ymin),
                  cv::Point2f(rel.box_sub.xmax, rel.box_sub.ymax),
                  cv::Scalar(color_b_sub, color_g_sub, color_r_sub), 2);

    LOG(INFO) << "\nxmin_sub = " << rel.box_sub.xmin
              << ", ymin_sub = " << rel.box_sub.ymin
              << ", xmax_sub = " << rel.box_sub.xmax
              << ", ymax_sub = " << rel.box_sub.ymax
              << ", label_sub = " << rel.box_sub.label
              << ", score_sub = " << rel.box_sub.score
              << "\nxmin_obj = " << rel.box_obj.xmin
              << ", ymin_obj = " << rel.box_obj.ymin
              << ", xmax_obj = " << rel.box_obj.xmax
              << ", ymax_obj = " << rel.box_obj.ymax
              << ", label_obj = " << rel.box_obj.label
              << ", score_obj = " << rel.box_obj.score
              << ",\nlabel_rel = " << rel.label
              << ", score_rel = " << rel.score;
  }
  cv::imwrite("result.jpg", im_mat_show);

  return 0;
}
