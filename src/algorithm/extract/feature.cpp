#include "feature.hpp"

namespace Algorithm {

ExtractFeature::ExtractFeature(const tron::MetaNetParam& meta_net_param, const Argument& argument)
    : IExtractMethod(argument) {
  net_.LoadXModel(ParamToBuffer(meta_net_param.network(0)), GetArgument(argument));

  const auto& inputs = net_.Inputs();
  CHECK_EQ(inputs.size(), 1);
  in_str_ = inputs[0];

  out_str_ = net_.Outputs();
  CHECK_GE(out_str_.size(), 1);

  in_type_ = net_.GetBlobTypeByName(in_str_);
  in_shape_ = net_.GetBlobShapeByName(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  argument_ = Argument(net_.GetArgument());

  in_format_ = argument_.GetSingleArgument<std::string>("in_format", "");
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", true);

  categories_ = argument.GetRepeatedArgument<std::string>("categories");
  CHECK_EQ(out_str_.size(), categories_.size());

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<std::string>("in_format", in_format_);
  pipeline_argument.AddSingleArgument<bool>("to_float", in_type_ == "float");
  SetPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  pipeline_argument.AddSingleArgument<std::string>("pipeline_info", pipeline_info_);
  SetPipeLine([&pipeline_type = pipeline_type_, &pipeline_argument] {
    return CreatePipeLine(pipeline_type, pipeline_argument);
  });
#endif
}

iexchange_sp ExtractFeature::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  for (const auto& out_str : out_str_) {
    const auto& shape = net_.GetBlobShapeByName(out_str);
    auto count = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
    const auto* data = net_.GetBlobDataByName<float>(out_str);
    exchange->out_data_map.insert({out_str, VecFloat(data, data + count)});
    exchange->out_shape_map.insert({out_str, shape});
  }

  return exchange;
}

iexchange_sp ExtractFeature::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  std::vector<const float*> out_data;
  std::map<std::string, VecInt> out_shape;
  VecInt out_num;
  for (int n = 0; n < out_str_.size(); ++n) {
    out_data.push_back(exchange->out_data_map[out_str_[n]].data());
    const auto& shape = exchange->out_shape_map[out_str_[n]];
    CHECK_GE(shape.size(), 2);
    CHECK_EQ(shape[0], exchange->batch_size);
    out_shape.insert({categories_[n], VecInt(shape.begin() + 1, shape.end())});
    out_num.push_back(std::accumulate(shape.begin() + 1, shape.end(), 1, std::multiplies<>()));
  }

  auto callback_exchange = std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto extract_exchange = std::make_shared<ExtractExchange>(callback_exchange);

  extract_exchange->results.resize(extract_exchange->batch_size);

  for (int b = 0; b < extract_exchange->batch_size; ++b) {
    auto& object = extract_exchange->results[b];
    for (int n = 0; n < out_str_.size(); ++n) {
      object.values.insert({categories_[n], VecFloat(out_data[n], out_data[n] + out_num[n])});
      out_data[n] += out_num[n];
    }
    object.shapes = out_shape;
  }

  return extract_exchange;
}

REGISTER_EXTRACT_METHOD(feature, ExtractFeature);
REGISTER_EXTRACT_METHOD(classify, ExtractFeature);
REGISTER_EXTRACT_METHOD(classification, ExtractFeature);

}  // namespace Algorithm
