#include "general.hpp"

namespace Algorithm {

DetectGeneral::DetectGeneral(const tron::MetaNetParam& meta_net_param, const Argument& argument)
    : IDetectMethod(argument) {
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

  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];

  argument_ = Argument(net_.GetArgument());

  in_format_ = argument_.GetSingleArgument<std::string>("in_format", "");
  num_classes_ = argument_.GetSingleArgument<int>("num_classes", 80);
  threshold_ = argument_.GetRepeatedArgument<float>("threshold");
  if (threshold_.empty()) {
    threshold_ = VecFloat(num_classes_, argument_.GetSingleArgument<float>("threshold", 0.2f));
  }
  CHECK_EQ(threshold_.size(), num_classes_);
  nms_threshold_ = argument_.GetSingleArgument<float>("nms_threshold", 0.3f);
  const auto& ignored_labels = argument_.GetRepeatedArgument<int>("ignored_labels");
  ignored_labels_.insert(ignored_labels.begin(), ignored_labels.end());
  output_max_score_ = argument_.GetSingleArgument<bool>("output_max_score", false);
  output_object_score_ = argument_.GetSingleArgument<bool>("output_object_score", false);
  output_min_max_box_ = argument_.GetSingleArgument<bool>("output_min_max_box", true);
  output_normalized_box_ = argument_.GetSingleArgument<bool>("output_normalized_box", false);
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", true);
  keep_ratio_ = argument_.GetSingleArgument<bool>("keep_ratio", true);
  align_center_ = argument_.GetSingleArgument<bool>("align_center", true);
  padding_value_ =
      argument_.GetRepeatedArgument<float>("padding_value", {103.53f, 116.28f, 123.675f});

  left_alignment_ = argument.GetSingleArgument<int>("left_alignment", 1);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddSingleArgument<bool>("align_center", align_center_);
  pipeline_argument.AddSingleArgument<int>("left_alignment", left_alignment_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);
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

void DetectGeneral::AmendBoxes(const VecSizeI& im_sizes, std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_sizes.size(), Gboxes->size());

  CustomAmendBoxes(Gboxes);

  for (int n = 0; n < im_sizes.size(); ++n) {
    const auto& im_size = im_sizes[n];
    if (keep_ratio_) {
      float r =
          std::max(static_cast<float>(im_size.h) / in_h_, static_cast<float>(im_size.w) / in_w_);
      int im_r_h = static_cast<int>(im_size.h / r), im_r_w = static_cast<int>(im_size.w / r);
      int pad_h = in_h_ - im_r_h, pad_w = in_w_ - im_r_w;
      int top = align_center_ ? (pad_h - pad_h / 2) : 0,
          left = align_center_ ? (pad_w - pad_w / 2) : 0;
      left = align_lo(left, left_alignment_);
      for (auto& box : Gboxes->at(n)) {
        box.xmin = (box.xmin - left) * r;
        box.xmax = (box.xmax - left) * r;
        box.ymin = (box.ymin - top) * r;
        box.ymax = (box.ymax - top) * r;
      }
    } else {
      float r_h = static_cast<float>(im_size.h) / in_h_,
            r_w = static_cast<float>(im_size.w) / in_w_;
      for (auto& box : Gboxes->at(n)) {
        box.xmin *= r_w;
        box.xmax *= r_w;
        box.ymin *= r_h;
        box.ymax *= r_h;
      }
    }
  }
}

void DetectGeneral::CustomAmendBoxes(std::vector<VecBoxF>* Gboxes) const {
  if (output_normalized_box_) {
    for (auto& boxes : *Gboxes) {
      for (auto& box : boxes) {
        box.xmin *= in_w_;
        box.xmax *= in_w_;
        box.ymin *= in_h_;
        box.ymax *= in_h_;
      }
    }
  }
}

iexchange_sp DetectGeneral::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  const auto& shape = net_.GetBlobShapeByName(out_str_);
  auto count = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  const auto* data = net_.GetBlobDataByName<float>(out_str_);
  exchange->out_data_map.insert({out_str_, VecFloat(data, data + count)});
  exchange->out_shape_map.insert({out_str_, shape});

  return exchange;
}

iexchange_sp DetectGeneral::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  const auto* out_data = exchange->out_data_map[out_str_].data();
  const auto& out_shape = exchange->out_shape_map[out_str_];

  int num_priors = out_shape[1], num_data = out_shape[2];

  CHECK_EQ(out_shape[0], exchange->batch_size);
  CHECK_EQ(num_data, output_max_score_ ? 6 : ((output_object_score_ ? 5 : 4) + num_classes_));

  auto callback_exchange = std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto detect_exchange = std::make_shared<DetectExchange>(callback_exchange);

  detect_exchange->results.resize(detect_exchange->batch_size);

  auto generate_box = [output_min_max_box = output_min_max_box_](const float* data) {
    BoxF box{};
    float loc_0 = data[0], loc_1 = data[1], loc_2 = data[2], loc_3 = data[3];
    if (output_min_max_box) {
      box.xmin = loc_0;
      box.ymin = loc_1;
      box.xmax = loc_2;
      box.ymax = loc_3;
    } else {
      box.xmin = loc_0 - loc_2 / 2;
      box.ymin = loc_1 - loc_3 / 2;
      box.xmax = loc_0 + loc_2 / 2;
      box.ymax = loc_1 + loc_3 / 2;
    }
    return box;
  };

  auto func = [&](int b) {
    VecBoxF boxes;
    const auto* out_data_ptr = out_data + b * num_priors * num_data;
    for (int n = 0; n < num_priors; ++n, out_data_ptr += num_data) {
      if (output_max_score_) {
        int label = static_cast<int>(out_data_ptr[0]);
        if (ignored_labels_.count(label) > 0) continue;
        float score = out_data_ptr[1];
        if (score > threshold_[label]) {
          auto box = generate_box(out_data_ptr + 2);
          box.label = label;
          box.score = score;
          boxes.push_back(box);
        }
      } else {
        for (int c = 0; c < num_classes_; ++c) {
          if (ignored_labels_.count(c) > 0) continue;
          float score =
              output_object_score_ ? out_data_ptr[4] * out_data_ptr[5 + c] : out_data_ptr[4 + c];
          if (score > threshold_[c]) {
            auto box = generate_box(out_data_ptr);
            box.label = c;
            box.score = score;
            boxes.push_back(box);
          }
        }
      }
    }
    detect_exchange->results[b] = std::move(boxes);
  };

  parallel_->Run(0, detect_exchange->batch_size, 1, func);

  AmendBoxes(detect_exchange->im_sizes, &detect_exchange->results);

  parallel_->Run(0, detect_exchange->batch_size, 1, [&](int b) {
    detect_exchange->results[b] =
        std::move(Helper::NMS(detect_exchange->results[b], nms_threshold_));
  });

  return detect_exchange;
}

REGISTER_DETECT_METHOD(ssd, DetectGeneral);
REGISTER_DETECT_METHOD(refinedet, DetectGeneral);
REGISTER_DETECT_METHOD(sparsercnn, DetectGeneral);
REGISTER_DETECT_METHOD(centernet, DetectGeneral);
REGISTER_DETECT_METHOD(general, DetectGeneral);

}  // namespace Algorithm
