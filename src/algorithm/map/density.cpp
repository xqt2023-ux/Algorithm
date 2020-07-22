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
  CHECK_GE(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);

  if (!arguments.GetSingleArgument<bool>("use_external_pipeline", false)) {
    Argument pipeline_arguments;
    pipeline_arguments.AddRepeatedArgument<int>("in_shape", in_shape_);
    pipeline_arguments.AddSingleArgument<bool>("is_bgr", is_bgr_);
    SetPipeLine(CreatePipeLine("ResizePipeLine", pipeline_arguments));
  }
}

void MapDensity::Predict(const std::vector<cv::Mat>& im_mats,
                         std::vector<cv::Mat>* maps) {
  maps->clear();

  in_data_.resize(im_mats.size() * in_num_);
  for (int n = 0; n < im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          pipeline_->Run({&im_mat}, {&im_dst});
          RunConvert({&im_dst}, {data});
        },
        im_mats[n], in_data_.data() + n * in_num_);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, in_data_.data() + count * in_num_}},
            {{in_str_, in_shape_}}, maps);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());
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
