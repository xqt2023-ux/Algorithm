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
  argument.AddRepeatedArgument<std::string>("categories",
                                            {"feature1", "feature2"});

  OCR ocr(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
          argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  VecString Gcontents;
  std::vector<VecFloat> Gscores;
  std::vector<std::map<std::string, VecFloat>> Gvalues;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      const std::function<void(
          const VecString&, const std::vector<VecFloat>&,
          const std::vector<std::map<std::string, VecFloat>>&)>& callback =
          [&Gcontents, &Gscores, &Gvalues, n, loop_count](
              const VecString& contents, const std::vector<VecFloat>& scores,
              const std::vector<std::map<std::string, VecFloat>>& values) {
            if (n == loop_count - 1) {
              Gcontents = contents, Gscores = scores, Gvalues = values;
            }
          };
      const auto& im_srcs = get_batch_data(im_mat, batch_size);
      ocr.Run(im_srcs, callback);
    } else {
      const auto& im_srcs = get_batch_data(*im_mat, batch_size);
      ocr.Run(im_srcs, Gcontents, Gscores, Gvalues);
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
