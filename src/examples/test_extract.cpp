#include "algorithm/algorithm.hpp"

#include "common/log.hpp"
#include "common/util.hpp"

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
  const auto& run_async = options["run_async"].as<bool>();

  std::vector<char> meta_net_data;
  if (!ReadBinaryFile(model_file, &meta_net_data)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument argument;
  argument.AddSingleArgument<bool>("enable_profiler", true);
  argument.AddSingleArgument<int>("net_id", net_id);
  argument.AddSingleArgument<std::string>("method", method);
  argument.AddSingleArgument<std::string>("backend_type", "Native");
  argument.AddSingleArgument<int>("device_id", 0);
  argument.AddSingleArgument<int>("max_batch_size", 8);
  argument.AddRepeatedArgument<std::string>("categories", {"feature"});
  argument.AddSingleArgument<int>("max_pipeline_thread", 4);

  Extract extract(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
                  argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<std::map<std::string, VecFloat>> Gvalues;
  std::vector<std::map<std::string, VecInt>> Gshapes;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      std::vector<std::shared_ptr<cv::Mat>> im_mats;
      for (int b = 0; b < batch_size; ++b) {
        im_mats.push_back(im_mat);
      }
      extract.Run<const std::vector<std::shared_ptr<cv::Mat>>&,
                  const std::function<void(
                      const std::vector<std::map<std::string, VecFloat>>&,
                      const std::vector<std::map<std::string, VecInt>>&)>&>(
          im_mats,
          [&Gvalues, &Gshapes, n, loop_count](
              const std::vector<std::map<std::string, VecFloat>>& values,
              const std::vector<std::map<std::string, VecInt>>& shapes) {
            if (n == loop_count - 1) {
              Gvalues = values;
              Gshapes = shapes;
            }
          });
    } else {
      VecBoxF boxes;
      for (int b = 0; b < batch_size; ++b) {
        boxes.emplace_back(0.f, 0.f, static_cast<float>(im_mat->cols),
                           static_cast<float>(im_mat->rows));
      }
      extract.Run<const cv::Mat&, const VecBoxF&,
                  std::vector<std::map<std::string, VecFloat>>&,
                  std::vector<std::map<std::string, VecInt>>&>(
          *im_mat, boxes, Gvalues, Gshapes);
    }
  }

  wait_for_result(Gvalues);

  std::string stats;
  extract.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  const auto& scores = Gvalues[0].at("feature");
  const auto& top_index = Util::top_k(scores, 3);
  for (const auto index : top_index) {
    LOG(INFO) << "index: " << index << ", value: " << scores[index];
  }

  return 0;
}
