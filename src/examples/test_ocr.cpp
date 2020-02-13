#include "algorithm/algorithm.hpp"

#include "common/io.hpp"
#include "common/log.hpp"
#include "common/util.hpp"

using namespace Algorithm;

int main(int argc, char const *argv[]) {
  std::string model_file("models/ssd/vehicle_plate_v9_merged.tronmodel");
  std::string im_file("data/static/s_green.png");

  int loop_count = 1, batch_size = 1;

  tron::MetaNetParam _meta_net_param, meta_net_param;
  if (!IO::ReadProtoFromBinaryFile(model_file, &_meta_net_param)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  meta_net_param.add_network()->CopyFrom(_meta_net_param.network(2));
  meta_net_param.mutable_model_info()->set_method("crnn");

  Argument arguments;
  arguments.AddSingleArgument<int>("gpu_id", 0);
  arguments.AddSingleArgument<std::string>("backend_type", "Native");

  OCR method(meta_net_param, arguments);

  const auto &im_mat = cv::imread(im_file);

  Profiler profiler;
  VecString Gcontents;
  std::vector<std::vector<float>> Gscores;
  for (int n = 0; n < loop_count; ++n) {
    VecBoxF boxes;
    for (int b = 0; b < batch_size; ++b) {
      boxes.push_back(BoxF(0, 0, im_mat.cols, im_mat.rows));
    }

    profiler.tic("Predict");
    method.Predict(im_mat, boxes, &Gcontents, &Gscores);
    profiler.toc("Predict");
  }
  LOG(INFO) << profiler.get_stats_str();

  const auto &content = Gcontents[0];
  LOG(INFO) << "content: " << content;

  return 0;
}
