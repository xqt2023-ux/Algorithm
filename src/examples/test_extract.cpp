#include "algorithm/algorithm.hpp"

#include "common/log.hpp"
#include "common/util.hpp"

#include <opencv2/opencv.hpp>

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  std::string model_file("models/classify/squeezenet_v1.1_merged.tronmodel");
  std::string im_file("data/static/cat.jpg");

  int loop_count = 1, batch_size = 1;

  std::vector<char> meta_net_data;
  if (!ReadBinaryFile(model_file, &meta_net_data)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument argument;
  argument.AddSingleArgument<bool>("enable_profiler", true);
  argument.AddSingleArgument<std::string>("backend_type", "Native");
  argument.AddSingleArgument<int>("device_id", 0);
  argument.AddSingleArgument<int>("max_batch_size", 8);
  argument.AddRepeatedArgument<std::string>("categories", {"feature"});

  Extract extract(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
                  argument);

  const auto& im_mat = cv::imread(im_file);

  std::vector<std::map<std::string, VecFloat>> Gvalues;
  for (int n = 0; n < loop_count; ++n) {
    VecBoxF boxes;
    for (int b = 0; b < batch_size; ++b) {
      boxes.emplace_back(0, 0, im_mat.cols, im_mat.rows);
    }

    extract.Run<const cv::Mat&, const VecBoxF&,
                std::vector<std::map<std::string, VecFloat>>&>(im_mat, boxes,
                                                               Gvalues);
  }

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
