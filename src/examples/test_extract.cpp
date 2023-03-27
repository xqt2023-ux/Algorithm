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
  argument.AddRepeatedArgument<std::string>("categories", {"feature"});

  Extract extract(meta_net_data.data(), static_cast<int>(meta_net_data.size()),
                  argument);

  const auto& im_mat = std::make_shared<cv::Mat>(cv::imread(im_file));

  std::vector<std::map<std::string, VecFloat>> Gvalues;
  std::vector<std::map<std::string, VecInt>> Gshapes;
  for (int n = 0; n < loop_count; ++n) {
    if (run_async) {
      const std::function<void(
          const std::vector<std::map<std::string, VecFloat>>&,
          const std::vector<std::map<std::string, VecInt>>&)>& callback =
          [&Gvalues, &Gshapes, n, loop_count](
              const std::vector<std::map<std::string, VecFloat>>& values,
              const std::vector<std::map<std::string, VecInt>>& shapes) {
            if (n == loop_count - 1) {
              Gvalues = values;
              Gshapes = shapes;
            }
          };
      const auto& im_srcs = get_batch_data(im_mat, batch_size);
      extract.Run(im_srcs, callback);
    } else {
      const auto& im_srcs = get_batch_data(*im_mat, batch_size);
      extract.Run(im_srcs, Gvalues, Gshapes);
    }
  }

  wait_for_result(Gvalues);

  std::string stats;
  extract.Run<const std::string&, std::string&>("GetStats", stats);
  LOG(INFO) << stats;

  const auto& scores = Gvalues[0].at("feature");
  const auto& top_index =
      Util::top_k(scores, std::min(3, static_cast<int>(scores.size())));
  for (const auto index : top_index) {
    LOG(INFO) << "index: " << index << ", value: " << scores[index];
  }

  return 0;
}
