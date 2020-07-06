#include "density.hpp"

namespace Algorithm {

MapDensity::MapDensity(const tron::MetaNetParam& meta_net_param,
                       const Shadow::ArgumentHelper& arguments)
    : IMapMethod(arguments) {
  net_.LoadXModel(meta_net_param.network(0), arguments);

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  const auto& out_blob = net_.out_blob();
  CHECK_EQ(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);

  pipeline_ =
      std::make_shared<CommonPipeLine>(in_c_, in_h_, in_w_, is_bgr_ ? 1 : 0);

  pipeline_->CreateThreadPool(
      arguments.GetSingleArgument<int>("max_pipeline_thread", 0));
}

void MapDensity::Predict(const std::vector<cv::Mat>& im_mats,
                         std::vector<cv::Mat>* maps) {
  maps->clear();

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    in_data_.resize(batch * in_num_);
    for (int b = 0; b < batch; ++b) {
      std::vector<const void*> inputs = {&im_mats[count++]};
      std::vector<void*> outputs = {in_data_.data() + b * in_num_};
      if (pipeline_->CanRunAsync()) {
        pipeline_->RunAsync(inputs, outputs);
      } else {
        pipeline_->Run(inputs, outputs, profiler_);
      }
    }
    pipeline_->Sync();

    in_shape_[0] = batch;

    Process({{in_str_, in_data_.data()}}, {{in_str_, in_shape_}}, maps);
  }
}

void MapDensity::Process(const std::map<std::string, void*>& data_map,
                         const std::map<std::string, VecInt>& shape_map,
                         std::vector<cv::Mat>* maps) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_);

  VecInt out_shape_squeeze(1, out_shape[0]);
  for (int n = 1; n < out_shape.size(); ++n) {
    if (out_shape[n] > 1) {
      out_shape_squeeze.push_back(out_shape[n]);
    }
  }

  CHECK_EQ(out_shape_squeeze.size(), 3);

  int batch = out_shape_squeeze[0], map_h = out_shape_squeeze[1],
      map_w = out_shape_squeeze[2];

  for (int b = 0; b < batch; ++b, out_data += map_h * map_w) {
    maps->push_back(
        cv::Mat(map_h, map_w, CV_32FC1,
                const_cast<void*>(static_cast<const void*>(out_data)))
            .clone());
  }
}

REGISTER_MAP_METHOD(density, MapDensity);

}  // namespace Algorithm
