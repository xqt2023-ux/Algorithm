#include "feature.hpp"

namespace Algorithm {

ExtractFeature::ExtractFeature(const tron::MetaNetParam& meta_net_param,
                               const Argument& argument)
    : IExtractMethod(argument) {
  net_.LoadXModel(ParamToBuffer(meta_net_param.network(0)),
                  GetArgument(argument));

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  if (net_.has_argument("out_blob")) {
    out_str_ = net_.get_repeated_argument<std::string>("out_blob");
  } else {
    out_str_ = net_.out_blob();
  }
  CHECK_GE(out_str_.size(), 1);

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);
  do_normalize_ = net_.get_single_argument<bool>("do_normalize", false);

  categories_ = argument.GetRepeatedArgument<std::string>("categories");
  CHECK_EQ(out_str_.size(), categories_.size());

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  pipeline_argument.AddSingleArgument<std::string>("pipeline_info",
                                                   pipeline_info_);
  SetSMCVPipeLine(CreatePipeLine(pipeline_type_, pipeline_argument));
#endif
}

void ExtractFeature::Predict(
    const std::vector<cv::Mat>& im_mats,
    std::vector<std::map<std::string, VecFloat>>* Gvalues,
    std::vector<std::map<std::string, VecInt>>* Gshapes) {
  auto in_data = AllocateData<float>(im_mats.size() * in_num_);

  for (int n = 0; n < im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          ocv_pipeline_->Run({&im_mat}, {&im_dst});
          RunOpenCVConvert({&im_dst}, {data});
        },
        im_mats[n], static_cast<float*>(in_data.get()) + n * in_num_);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, static_cast<float*>(in_data.get()) + count * in_num_}},
            {{in_str_, in_shape_}}, Gvalues, Gshapes);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());
}

#if defined(USE_SMCV)
void ExtractFeature::Predict(
    const std::vector<sm_image>& im_srcs,
    std::vector<std::map<std::string, VecFloat>>* Gvalues,
    std::vector<std::map<std::string, VecInt>>* Gshapes) {
  auto in_data = AllocateData<float>(im_srcs.size() * in_num_);

  for (int n = 0; n < im_srcs.size(); ++n) {
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          smcv_pipeline_->Run({&im_src, context_.get()}, {data});
        },
        im_srcs[n], static_cast<float*>(in_data.get()) + n * in_num_);
  }

  int count = 0;
  while (count < im_srcs.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, static_cast<float*>(in_data.get()) + count * in_num_}},
            {{in_str_, in_shape_}}, Gvalues, Gshapes);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());
}
#endif

void ExtractFeature::Process(
    const std::map<std::string, void*>& data_map,
    const std::map<std::string, VecInt>& shape_map,
    std::vector<std::map<std::string, VecFloat>>* Gvalues,
    std::vector<std::map<std::string, VecInt>>* Gshapes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(ConvertDataMap(data_map), shape_map);
  profiler_->toc("Forward");

  std::vector<const float*> out_data;
  std::map<std::string, VecInt> out_shape;
  VecInt out_num;
  for (int n = 0; n < out_str_.size(); ++n) {
    out_data.push_back(net_.GetBlobDataByName<float>(out_str_[n]));
    const auto& shape = net_.GetBlobShapeByName<float>(out_str_[n]);
    CHECK_GE(shape.size(), 2);
    CHECK_EQ(shape[0], in_shape_[0]);
    out_shape.insert({categories_[n], VecInt(shape.begin() + 1, shape.end())});
    out_num.push_back(std::accumulate(shape.begin() + 1, shape.end(), 1,
                                      std::multiplies<int>()));
  }

  for (int b = 0; b < in_shape_[0]; ++b) {
    std::map<std::string, VecFloat> fea_map;
    for (int n = 0; n < out_str_.size(); ++n) {
      VecFloat feature(out_data[n], out_data[n] + out_num[n]);
      if (do_normalize_) {
        Helper::Normalize(feature);
      }
      fea_map.insert({categories_[n], std::move(feature)});
      out_data[n] += out_num[n];
    }
    Gvalues->push_back(std::move(fea_map));
    Gshapes->push_back(out_shape);
  }
}

iexchange_sp ExtractFeature::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Forward(exchange->in_data_map, exchange->in_shape_map);

  for (const auto& out_str : out_str_) {
    const auto& shape = net_.GetBlobShapeByName<float>(out_str);
    auto count =
        std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
    auto data = net_.GetBlobDataByName<float>(out_str);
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
    out_num.push_back(std::accumulate(shape.begin() + 1, shape.end(), 1,
                                      std::multiplies<int>()));
  }

  auto callback_exchange =
      std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto extract_exchange = std::make_shared<ExtractExchange>(callback_exchange);

  extract_exchange->results.resize(extract_exchange->batch_size);

  for (int b = 0; b < extract_exchange->batch_size; ++b) {
    auto& object = extract_exchange->results[b];
    for (int n = 0; n < out_str_.size(); ++n) {
      VecFloat feature(out_data[n], out_data[n] + out_num[n]);
      if (do_normalize_) {
        Helper::Normalize(feature);
      }
      object.values.insert({categories_[n], std::move(feature)});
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
