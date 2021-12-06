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

  Hoi hoi(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<VecRelF> Grels;
  for (int n = 0; n < loop_count; ++n) {
    if (enable_async) {
      std::vector<std::shared_ptr<cv::Mat>> im_mats;
      for (int b = 0; b < batch_size; ++b) {
        im_mats.push_back(im_mat);
      }
      hoi.Run<const std::vector<std::shared_ptr<cv::Mat>>&,
              const std::function<void(const std::vector<VecRelF>&)>&>(
          im_mats, [&Grels, n, loop_count](const std::vector<VecRelF>& rels) {
            if (n == loop_count - 1) {
              Grels = rels;
            }
          });
    } else {
      std::vector<cv::Mat> im_mats;
      for (int b = 0; b < batch_size; ++b) {
        im_mats.push_back(*im_mat);
      }
      hoi.Run<const std::vector<cv::Mat>&, std::vector<VecRelF>&>(im_mats,
                                                                  Grels);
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
  cv::imshow("image", im_mat_show);
  cv::waitKey(0);

  return 0;
}
