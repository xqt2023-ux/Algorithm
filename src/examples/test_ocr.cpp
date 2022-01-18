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

  OCR ocr(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  VecString Gcontents;
  std::vector<VecFloat> Gscores;
  std::vector<std::map<std::string, VecFloat>> Gvalues;
  for (int n = 0; n < loop_count; ++n) {
    if (enable_async) {
      std::vector<std::shared_ptr<cv::Mat>> im_mats;
      for (int b = 0; b < batch_size; ++b) {
        im_mats.push_back(im_mat);
      }
      ocr.Run<const std::vector<std::shared_ptr<cv::Mat>>&,
              const std::function<void(
                  const VecString&, const std::vector<VecFloat>&,
                  const std::vector<std::map<std::string, VecFloat>>&)>&>(
          im_mats,
          [&Gcontents, &Gscores, &Gvalues, n, loop_count](
              const VecString& contents, const std::vector<VecFloat>& scores,
              const std::vector<std::map<std::string, VecFloat>>& values) {
            if (n == loop_count - 1) {
              Gcontents = contents, Gscores = scores, Gvalues = values;
            }
          });
    } else {
      VecBoxF boxes;
      for (int b = 0; b < batch_size; ++b) {
        boxes.emplace_back(0.f, 0.f, static_cast<float>(im_mat->cols),
                           static_cast<float>(im_mat->rows));
      }
      ocr.Run<const cv::Mat&, const VecBoxF&, VecString&,
              std::vector<VecFloat>&,
              std::vector<std::map<std::string, VecFloat>>&>(
          *im_mat, boxes, Gcontents, Gscores, Gvalues);
    }
  }

  wait_for_result(Gcontents);

  std::string stats;
  ocr.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  const auto& content = Gcontents[0];
  LOG(INFO) << "content: " << content;

  return 0;
}
