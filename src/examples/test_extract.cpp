#include "algorithm/algorithm.hpp"

#include "common/io.hpp"
#include "common/log.hpp"
#include "common/util.hpp"

using namespace Algorithm;

int main(int argc, char const *argv[]) {
  std::string model_file("models/classify/squeezenet_v1.1_merged.tronmodel");
  std::string im_file("data/static/cat.jpg");

  int loop_count = 1, batch_size = 1;

  tron::MetaNetParam meta_net_param;
  if (!IO::ReadProtoFromBinaryFile(model_file, &meta_net_param)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  meta_net_param.mutable_model_info()->set_method("feature");

  Argument arguments;
  arguments.AddSingleArgument<int>("gpu_id", 0);
  arguments.AddSingleArgument<std::string>("backend_type", "Native");

  Extract method(meta_net_param, arguments);

  const auto &im_mat = cv::imread(im_file);

  Profiler profiler;
  std::vector<std::map<std::string, std::vector<float>>> Gvalues;
  for (int n = 0; n < loop_count; ++n) {
    VecBoxF boxes;
    for (int b = 0; b < batch_size; ++b) {
      boxes.push_back(BoxF(0, 0, im_mat.cols, im_mat.rows));
    }

    profiler.tic("Predict");
    method.Predict(im_mat, boxes, &Gvalues);
    profiler.toc("Predict");
  }
  LOG(INFO) << profiler.get_stats_str();

  const auto &scores = Gvalues[0].at("feature");
  const auto &top_index = Util::top_k(scores, 3);
  for (const auto index : top_index) {
    LOG(INFO) << "index: " << index << ", value: " << scores[index];
  }

  return 0;
}
