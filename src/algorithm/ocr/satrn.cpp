#include "satrn.hpp"

namespace Algorithm {

OCRSATRN::OCRSATRN(const tron::MetaNetParam& meta_net_param, const Argument& argument)
    : IOCRMethod(argument) {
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
  keys_ = argument_.GetRepeatedArgument<std::string>("keys");
  padding_ = argument_.GetSingleArgument<bool>("padding", false);

  categories_ = argument.GetRepeatedArgument<std::string>("categories");
  CHECK_EQ(out_str_.size(), categories_.size() + 1);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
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

iexchange_sp OCRSATRN::ForwardProcess(const iexchange_sp& exchange) {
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

iexchange_sp OCRSATRN::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  std::vector<const float*> out_data;
  std::vector<VecInt> out_shape;
  for (const auto& out_str : out_str_) {
    out_data.push_back(exchange->out_data_map[out_str].data());
    out_shape.push_back(exchange->out_shape_map[out_str]);
  }

  auto callback_exchange = std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto ocr_exchange = std::make_shared<OCRExchange>(callback_exchange);

  ocr_exchange->results.resize(ocr_exchange->batch_size);

  auto func = [&](int b) {
    auto& object = ocr_exchange->results[b];

    int out_c = out_shape[0][1], num_classes = out_shape[0][2];

    CHECK_GE(keys_.size(), padding_ ? num_classes - 2 : num_classes - 1);
    VecInt seq(out_c);
    VecFloat seq_score(out_c);
    const auto* out_data_ptr = out_data[0] + b * out_c * num_classes;
    for (int c = 0; c < out_c; ++c, out_data_ptr += num_classes) {
      const float* max_score = std::max_element(out_data_ptr, out_data_ptr + num_classes);
      seq[c] = static_cast<int>(std::distance(out_data_ptr, max_score));
      seq_score[c] = *max_score;
    }

    for (int c = 0; c < out_c; ++c) {
      if (seq[c] == num_classes - 1 && !padding_) break;
      if (seq[c] == num_classes - 1 && padding_) continue;
      if (seq[c] == num_classes - 2 && padding_) break;
      object.content.append(keys_[seq[c]]);
      object.scores.push_back(seq_score[c]);
    }

    for (int n = 1; n < out_data.size(); ++n) {
      const auto& shape = out_shape[n];
      CHECK_GE(shape.size(), 2);
      CHECK_EQ(shape[0], ocr_exchange->batch_size);
      int out_num = std::accumulate(shape.begin() + 1, shape.end(), 1, std::multiplies<>());
      const auto* fea_ptr = out_data[n] + b * out_num;
      object.values.insert({categories_[n - 1], VecFloat(fea_ptr, fea_ptr + out_num)});
    }
  };

  parallel_->Run(0, ocr_exchange->batch_size, 1, func);

  return ocr_exchange;
}

REGISTER_OCR_METHOD(satrn, OCRSATRN);

}  // namespace Algorithm
