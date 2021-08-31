#include "algorithm/algorithm.hpp"

#include "common/log.hpp"

#include <opencv2/opencv.hpp>

using namespace Algorithm;

int main(int argc, char const* argv[]) {
  std::string model_file("models/ssd/vehicle_plate_v11_merged.tronmodel");
  std::string im_file("data/static/s_green.png");

  int loop_count = 1, batch_size = 1;

  std::vector<char> meta_net_data;
  if (!ReadBinaryFile(model_file, &meta_net_data)) {
    LOG(FATAL) << "Load model " << model_file << " error";
  }

  Argument argument;
  argument.AddSingleArgument<bool>("enable_profiler", true);
  argument.AddSingleArgument<int>("net_id", 2);
  argument.AddSingleArgument<std::string>("method", "crnn");
  argument.AddSingleArgument<std::string>("backend_type", "Native");
  argument.AddSingleArgument<int>("device_id", 0);
  argument.AddSingleArgument<int>("max_batch_size", 8);

  OCR ocr(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = cv::imread(im_file);

  VecString Gcontents;
  std::vector<VecFloat> Gscores;
  for (int n = 0; n < loop_count; ++n) {
    VecBoxF boxes;
    for (int b = 0; b < batch_size; ++b) {
      boxes.emplace_back(0.f, 0.f, static_cast<float>(im_mat.cols),
                         static_cast<float>(im_mat.rows));
    }

    ocr.Run<const cv::Mat&, const VecBoxF&, VecString&, std::vector<VecFloat>&>(
        im_mat, boxes, Gcontents, Gscores);
  }

  std::string stats;
  ocr.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  const auto& content = Gcontents[0];
  LOG(INFO) << "content: " << content;

  return 0;
}
