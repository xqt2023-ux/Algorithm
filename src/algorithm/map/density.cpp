#include "density.hpp"

namespace Algorithm {

MapDensity::MapDensity(const tron::MetaNetParam& meta_net_param, const Argument& argument)
    : IMapMethod(argument) {
  net_.LoadXModel(ParamToBuffer(meta_net_param.network(0)), GetArgument(argument));

  const auto& inputs = net_.Inputs();
  CHECK_EQ(inputs.size(), 1);
  in_str_ = inputs[0];

  const auto& outputs = net_.Outputs();
  CHECK_GE(outputs.size(), 1);
  out_str_ = outputs[0];

  in_type_ = net_.GetBlobTypeByName(in_str_);
  in_shape_ = net_.GetBlobShapeByName(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  num_data_ = in_c_ * in_h_ * in_w_ * GetElementSize(in_type_);

  argument_ = Argument(net_.GetArgument());

  in_format_ = argument_.GetSingleArgument<std::string>("in_format", "");
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", true);

  num_data_ /= get_data_length_div(in_format_);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<std::string>("in_format", in_format_);
  pipeline_argument.AddSingleArgument<bool>("to_float", in_type_ == "float");
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
}

void MapDensity::Predict(const std::vector<cv::Mat>& im_mats, std::vector<cv::Mat>* maps) {
  auto in_data = AllocateData<std::uint8_t>(im_mats.size() * num_data_);

  for (int n = 0; n < im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) { ocv_pipeline_->Run({&im_mat}, {data}); },
        im_mats[n], in_data.get() + n * num_data_);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, in_data.get() + count * num_data_}}, {{in_str_, in_shape_}}, maps);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());
}

void MapDensity::Process(const std::map<std::string, void*>& data_map,
                         const std::map<std::string, VecInt>& shape_map,
                         std::vector<cv::Mat>* maps) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Run(ConvertDataMap(data_map), shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName(out_str_);

  VecInt out_shape_squeeze(1, out_shape[0]);
  for (int n = 1; n < out_shape.size(); ++n) {
    if (out_shape[n] > 1) {
      out_shape_squeeze.push_back(out_shape[n]);
    }
  }

  CHECK_EQ(out_shape_squeeze.size(), 3);

  int batch = out_shape_squeeze[0], map_h = out_shape_squeeze[1], map_w = out_shape_squeeze[2];

  for (int b = 0; b < batch; ++b, out_data += map_h * map_w) {
    maps->push_back(
        cv::Mat(map_h, map_w, CV_32FC1, const_cast<void*>(static_cast<const void*>(out_data)))
            .clone());
  }
}

iexchange_sp MapDensity::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  const auto& shape = net_.GetBlobShapeByName(out_str_);
  auto count = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  const auto* data = net_.GetBlobDataByName<float>(out_str_);
  exchange->out_data_map.insert({out_str_, VecFloat(data, data + count)});
  exchange->out_shape_map.insert({out_str_, shape});

  return exchange;
}

iexchange_sp MapDensity::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  const auto* out_data = exchange->out_data_map[out_str_].data();
  const auto& out_shape = exchange->out_shape_map[out_str_];

  CHECK_EQ(out_shape[0], exchange->batch_size);

  VecInt out_shape_squeeze(1, out_shape[0]);
  for (int n = 1; n < out_shape.size(); ++n) {
    if (out_shape[n] > 1) {
      out_shape_squeeze.push_back(out_shape[n]);
    }
  }

  CHECK_EQ(out_shape_squeeze.size(), 3);

  int map_h = out_shape_squeeze[1], map_w = out_shape_squeeze[2];

  auto callback_exchange = std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto map_exchange = std::make_shared<MapExchange>(callback_exchange);

  for (int b = 0; b < map_exchange->batch_size; ++b, out_data += map_h * map_w) {
    map_exchange->results.push_back(
        cv::Mat(map_h, map_w, CV_32FC1, const_cast<void*>(static_cast<const void*>(out_data)))
            .clone());
  }

  return map_exchange;
}

REGISTER_MAP_METHOD(density, MapDensity);

}  // namespace Algorithm
