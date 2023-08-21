#include "rotate.hpp"

#if defined(_WIN32)
#include <corecrt_math_defines.h>
#endif

namespace Algorithm {

LandmarkROTATE::LandmarkROTATE(const tron::MetaNetParam& meta_net_param, const Argument& argument)
    : ILandmarkMethod(argument) {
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
  num_classes_ = argument_.GetSingleArgument<int>("num_classes", 2);
  omega_ = argument_.GetSingleArgument<int>("omega", 1);
  angle_range_ = argument_.GetSingleArgument<int>("angle_range", 180);
  angle_offset_ = argument_.GetSingleArgument<int>("angle_offset", 90);

  in_format_ = argument_.GetSingleArgument<std::string>("in_format", "");
  threshold_ = argument_.GetRepeatedArgument<float>("threshold");
  nms_threshold_ = argument_.GetSingleArgument<float>("nms_threshold", 0.3f);
  if (threshold_.empty()) {
    threshold_ = VecFloat(num_classes_, argument_.GetSingleArgument<float>("threshold", 0.6f));
  }
  CHECK_EQ(threshold_.size(), num_classes_);
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", true);
  keep_ratio_ = argument_.GetSingleArgument<bool>("keep_ratio", true);
  align_center_ = argument_.GetSingleArgument<bool>("align_center", true);
  padding_value_ = argument_.GetRepeatedArgument<float>("padding_value", {255.0f, 255.0f, 255.0f});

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

void LandmarkROTATE::AmendPolygons(const VecSizeI& im_sizes,
                                   std::vector<VecPolygonF>* Gpolygons) const {
  CHECK_EQ(im_sizes.size(), Gpolygons->size());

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
      for (auto& polygon : Gpolygons->at(n)) {
        for (auto& point : polygon.points) {
          point.x = (point.x - left) * r;
          point.y = (point.y - top) * r;
        }
      }
    } else {
      float r_h = static_cast<float>(im_size.h) / in_h_,
            r_w = static_cast<float>(im_size.w) / in_w_;
      for (auto& polygon : Gpolygons->at(n)) {
        for (auto& point : polygon.points) {
          point.x *= r_w;
          point.y *= r_h;
        }
      }
    }
  }
}

iexchange_sp LandmarkROTATE::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  const auto& shape = net_.GetBlobShapeByName(out_str_);
  auto count = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  const auto* data = net_.GetBlobDataByName<float>(out_str_);
  exchange->out_data_map.insert({out_str_, VecFloat(data, data + count)});
  exchange->out_shape_map.insert({out_str_, shape});

  return exchange;
}

iexchange_sp LandmarkROTATE::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  const auto* out_data = exchange->out_data_map[out_str_].data();
  const auto& out_shape = exchange->out_shape_map[out_str_];

  CHECK_EQ(out_shape[0], exchange->batch_size);

  int num_priors = out_shape[1], num_data = out_shape[2];

  auto callback_exchange = std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto landmark_exchange = std::make_shared<LandmarkExchange>(callback_exchange);

  landmark_exchange->results.resize(landmark_exchange->batch_size);

  auto func = [&](int b) {
    VecBoxF boxes;
    VecFloat angles;
    const auto* out_data_ptr = out_data + b * num_priors * num_data;
    for (int n = 0; n < num_priors; ++n, out_data_ptr += num_data) {
      for (int c = 0; c < num_classes_; ++c) {
        float score = out_data_ptr[4 + c];
        if (score > threshold_[c]) {
          int angle_size = num_data - num_classes_ - 4;
          VecFloat angle_pred = VecFloat(out_data_ptr + 4 + num_classes_, out_data_ptr + num_data);
          if (angle_size > 1) {
            auto value_iter = std::max_element(angle_pred.begin(), angle_pred.end());
            auto angle_cls_inds = std::distance(angle_pred.begin(), value_iter);
            int angle_pred_value =
                static_cast<int>((angle_cls_inds + 0.5) * omega_) % angle_range_ - angle_offset_;
            float angle = angle_pred_value * (M_PI / 180);
            angles.push_back(angle);
          } else {
            float angle = angle_pred[0];
            angles.push_back(angle);
          }
          BoxF box{};
          box.label = c;
          box.score = score;
          box.xmin = out_data_ptr[0];
          box.ymin = out_data_ptr[1];
          box.xmax = out_data_ptr[2];
          box.ymax = out_data_ptr[3];
          boxes.push_back(box);
        }
      }
    }

    std::stable_sort(boxes.begin(), boxes.end(), [](const BoxF& box_a, const BoxF& box_b) {
      return box_a.score > box_b.score;
    });
    for (int i = 0; i < boxes.size(); ++i) {
      auto& box_i = boxes[i];
      if (box_i.label == -1) continue;
      for (int j = i + 1; j < boxes.size(); ++j) {
        auto& box_j = boxes[j];
        if (box_j.label == -1 || box_i.label != box_j.label) continue;
        if (Helper::IoU(box_i, box_j) > nms_threshold_) {
          box_j.label = -1;
        }
      }
    }

    CHECK_EQ(boxes.size(), angles.size());
    for (int i = 0; i < boxes.size(); i++) {
      if (boxes[i].label == -1) continue;
      Polygon<float> polygon;
      auto box_w = boxes[i].xmax - boxes[i].xmin;
      auto box_h = boxes[i].ymax - boxes[i].ymin;
      auto box_xc = (boxes[i].xmax + boxes[i].xmin) / 2;
      auto box_yc = (boxes[i].ymax + boxes[i].ymin) / 2;
      auto wx = box_w / 2 * std::cos(angles[i]);
      auto wy = box_w / 2 * std::sin(angles[i]);
      auto hx = -box_h / 2 * std::sin(angles[i]);
      auto hy = box_h / 2 * std::cos(angles[i]);
      polygon.points.emplace_back(box_xc - wx - hx, box_yc - wy - hy);
      polygon.points.emplace_back(box_xc + wx - hx, box_yc + wy - hy);
      polygon.points.emplace_back(box_xc + wx + hx, box_yc + wy + hy);
      polygon.points.emplace_back(box_xc - wx + hx, box_yc - wy + hy);
      polygon.label = boxes[i].label;
      polygon.score = boxes[i].score;
      landmark_exchange->results[b].push_back(std::move(polygon));
    }
  };

  parallel_->Run(0, landmark_exchange->batch_size, 1, func);

  AmendPolygons(landmark_exchange->im_sizes, &landmark_exchange->results);

  return landmark_exchange;
}

REGISTER_LANDMARK_METHOD(rotate, LandmarkROTATE);

}  // namespace Algorithm
