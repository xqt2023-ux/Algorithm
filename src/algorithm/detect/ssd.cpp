#include "ssd.hpp"

namespace Algorithm {

DetectSSD::DetectSSD(const tron::MetaNetParam& meta_net_param,
                     const Argument& argument)
    : IDetectMethod(argument) {
  net_.LoadXModel(ParamToBuffer(meta_net_param.network(0)),
                  GetArgument(argument));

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

  num_classes_ = argument_.GetSingleArgument<int>("num_classes", 80);
  threshold_ = argument_.GetRepeatedArgument<float>("threshold");
  if (threshold_.empty()) {
    threshold_ = VecFloat(
        num_classes_, argument_.GetSingleArgument<float>("threshold", 0.6f));
  }
  CHECK_EQ(threshold_.size(), num_classes_);
  nms_threshold_ = argument_.GetSingleArgument<float>("nms_threshold", 0.3f);
  background_label_id_ =
      argument_.GetSingleArgument<int>("background_label_id", 0);
  const auto& selected_labels =
      argument_.GetRepeatedArgument<int>("selected_labels");
  selected_labels_.insert(selected_labels.begin(), selected_labels.end());
  output_max_score_ =
      argument_.GetSingleArgument<bool>("output_max_score", true);
  output_normalized_box_ =
      argument_.GetSingleArgument<bool>("output_normalized_box", true);
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", true);
  keep_ratio_ = argument_.GetSingleArgument<bool>("keep_ratio", false);
  align_center_ = argument_.GetSingleArgument<bool>("align_center", true);
  padding_value_ = argument_.GetRepeatedArgument<float>(
      "padding_value", {103.53f, 116.28f, 123.675f});

  left_alignment_ = argument.GetSingleArgument<int>("left_alignment", 1);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddSingleArgument<bool>("align_center", align_center_);
  pipeline_argument.AddSingleArgument<int>("left_alignment", left_alignment_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);
  pipeline_argument.AddSingleArgument<bool>("to_float", in_type_ == "float");
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  pipeline_argument.AddSingleArgument<std::string>("pipeline_info",
                                                   pipeline_info_);
  SetSMCVPipeLine(CreatePipeLine(pipeline_type_, pipeline_argument));
#endif
}

void DetectSSD::Predict(const std::vector<cv::Mat>& im_mats,
                        std::vector<VecBoxF>* Gboxes) {
  auto in_data = AllocateData<std::uint8_t>(im_mats.size() * num_data_);

  VecSizeI im_sizes;
  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          ocv_pipeline_->Run({&im_mat}, {data});
        },
        im_mat, in_data.get() + n * num_data_);
    im_sizes.emplace_back(im_mat.cols, im_mat.rows);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<VecBoxF> Bboxes;
    Process({{in_str_, in_data.get() + count * num_data_}},
            {{in_str_, in_shape_}}, &Bboxes);
    Gboxes->insert(Gboxes->end(), Bboxes.begin(), Bboxes.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_sizes, Gboxes);
}

void DetectSSD::Predict(const std::vector<cv::Mat>& im_mats,
                        const std::vector<void*>& im_data,
                        std::vector<VecBoxF>* Gboxes) {
  auto in_data = AllocateData<std::uint8_t>(max_batch_size_ * num_data_);

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  VecSizeI im_sizes;
  for (auto batch : batch_sizes) {
    for (int b = 0; b < batch; ++b) {
      im_sizes.emplace_back(im_mats[count].cols, im_mats[count].rows);
      context_->allocator()->copy(num_data_, im_data[count++],
                                  in_data.get() + b * num_data_);
    }
    context_->synchronize();
    in_shape_[0] = batch;
    std::vector<VecBoxF> Bboxes;
    Process({{in_str_, in_data.get()}}, {{in_str_, in_shape_}}, &Bboxes);
    Gboxes->insert(Gboxes->end(), Bboxes.begin(), Bboxes.end());
  }

  AmendBoxes(im_sizes, Gboxes);
}

#if defined(USE_SMCV)
void DetectSSD::Predict(const std::vector<sm_image>& im_srcs,
                        std::vector<VecBoxF>* Gboxes) {
  int num_data =
      num_data_ / (im_srcs.empty() ? 1 : get_data_length_div(im_srcs.back()));

  auto in_data = AllocateData<std::uint8_t>(im_srcs.size() * num_data);

  VecSizeI im_sizes;
  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          smcv_pipeline_->Run({&im_src, context_.get()}, {data});
        },
        im_src, in_data.get() + n * num_data);
    im_sizes.emplace_back(im_src.width, im_src.height);
  }

  int count = 0;
  while (count < im_srcs.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<VecBoxF> Bboxes;
    Process({{in_str_, in_data.get() + count * num_data}},
            {{in_str_, in_shape_}}, &Bboxes);
    Gboxes->insert(Gboxes->end(), Bboxes.begin(), Bboxes.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_sizes, Gboxes);
}
#endif

void DetectSSD::Process(const std::map<std::string, void*>& data_map,
                        const std::map<std::string, VecInt>& shape_map,
                        std::vector<VecBoxF>* Bboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Run(ConvertDataMap(data_map), shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName(out_str_);

  int batch = out_shape[0], num_priors = out_shape[1], num_data = out_shape[2];

  CHECK_EQ(num_data, output_max_score_ ? 6 : (4 + num_classes_));

  Bboxes->resize(batch);

  auto func = [&](int b) {
    VecBoxF boxes;
    const auto* out_data_ptr = out_data + b * num_priors * num_data;
    for (int n = 0; n < num_priors; ++n, out_data_ptr += num_data) {
      if (output_max_score_) {
        int label = static_cast<int>(out_data_ptr[0]);
        if (label == background_label_id_) continue;
        if (!selected_labels_.empty() && !selected_labels_.count(label))
          continue;
        float score = out_data_ptr[1];
        if (score > threshold_[label]) {
          BoxF box{};
          box.label = label;
          box.score = score;
          box.xmin = out_data_ptr[2];
          box.ymin = out_data_ptr[3];
          box.xmax = out_data_ptr[4];
          box.ymax = out_data_ptr[5];
          boxes.push_back(std::move(box));
        }
      } else {
        for (int c = 0; c < num_classes_; ++c) {
          if (c == background_label_id_) continue;
          if (!selected_labels_.empty() && !selected_labels_.count(c)) continue;
          float score = out_data_ptr[4 + c];
          if (score > threshold_[c]) {
            BoxF box{};
            box.label = c;
            box.score = score;
            box.xmin = out_data_ptr[0];
            box.ymin = out_data_ptr[1];
            box.xmax = out_data_ptr[2];
            box.ymax = out_data_ptr[3];
            boxes.push_back(std::move(box));
          }
        }
      }
    }
    Bboxes->at(b) = std::move(Helper::NMS(boxes, nms_threshold_));
  };

  parallel_->Run(0, batch, 1, func);
}

void DetectSSD::AmendBoxes(const VecSizeI& im_sizes,
                           std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_sizes.size(), Gboxes->size());

  if (!output_normalized_box_) {
    for (int n = 0; n < im_sizes.size(); ++n) {
      for (auto& box : Gboxes->at(n)) {
        box.xmin /= in_w_;
        box.xmax /= in_w_;
        box.ymin /= in_h_;
        box.ymax /= in_h_;
      }
    }
  }

  for (int n = 0; n < im_sizes.size(); ++n) {
    const auto& im_size = im_sizes[n];
    if (keep_ratio_) {
      float r = std::max(static_cast<float>(im_size.h) / in_h_,
                         static_cast<float>(im_size.w) / in_w_);
      int im_r_h = static_cast<int>(im_size.h / r),
          im_r_w = static_cast<int>(im_size.w / r);
      int pad_h = in_h_ - im_r_h, pad_w = in_w_ - im_r_w;
      int top = align_center_ ? (pad_h - pad_h / 2) : 0,
          left = align_center_ ? (pad_w - pad_w / 2) : 0;
      left = align_lo(left, left_alignment_);
      for (auto& box : Gboxes->at(n)) {
        box.xmin = (box.xmin * in_w_ - left) * r;
        box.xmax = (box.xmax * in_w_ - left) * r;
        box.ymin = (box.ymin * in_h_ - top) * r;
        box.ymax = (box.ymax * in_h_ - top) * r;
      }
    } else {
      for (auto& box : Gboxes->at(n)) {
        box.xmin *= im_size.w;
        box.xmax *= im_size.w;
        box.ymin *= im_size.h;
        box.ymax *= im_size.h;
      }
    }
  }
}

iexchange_sp DetectSSD::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  const auto& shape = net_.GetBlobShapeByName(out_str_);
  auto count =
      std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  auto data = net_.GetBlobDataByName<float>(out_str_);
  exchange->out_data_map.insert({out_str_, VecFloat(data, data + count)});
  exchange->out_shape_map.insert({out_str_, shape});

  return exchange;
}

iexchange_sp DetectSSD::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  const auto* out_data = exchange->out_data_map[out_str_].data();
  const auto& out_shape = exchange->out_shape_map[out_str_];

  int num_priors = out_shape[1], num_data = out_shape[2];

  CHECK_EQ(out_shape[0], exchange->batch_size);
  CHECK_EQ(num_data, output_max_score_ ? 6 : (4 + num_classes_));

  auto callback_exchange =
      std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto detect_exchange = std::make_shared<DetectExchange>(callback_exchange);

  detect_exchange->results.resize(detect_exchange->batch_size);

  auto func = [&](int b) {
    VecBoxF boxes;
    const auto* out_data_ptr = out_data + b * num_priors * num_data;
    for (int n = 0; n < num_priors; ++n, out_data_ptr += num_data) {
      if (output_max_score_) {
        int label = static_cast<int>(out_data_ptr[0]);
        if (label == background_label_id_) continue;
        if (!selected_labels_.empty() && !selected_labels_.count(label))
          continue;
        float score = out_data_ptr[1];
        if (score > threshold_[label]) {
          BoxF box{};
          box.label = label;
          box.score = score;
          box.xmin = out_data_ptr[2];
          box.ymin = out_data_ptr[3];
          box.xmax = out_data_ptr[4];
          box.ymax = out_data_ptr[5];
          boxes.push_back(std::move(box));
        }
      } else {
        for (int c = 0; c < num_classes_; ++c) {
          if (c == background_label_id_) continue;
          if (!selected_labels_.empty() && !selected_labels_.count(c)) continue;
          float score = out_data_ptr[4 + c];
          if (score > threshold_[c]) {
            BoxF box{};
            box.label = c;
            box.score = score;
            box.xmin = out_data_ptr[0];
            box.ymin = out_data_ptr[1];
            box.xmax = out_data_ptr[2];
            box.ymax = out_data_ptr[3];
            boxes.push_back(std::move(box));
          }
        }
      }
    }
    detect_exchange->results[b] = std::move(Helper::NMS(boxes, nms_threshold_));
  };

  parallel_->Run(0, detect_exchange->batch_size, 1, func);

  AmendBoxes(detect_exchange->im_sizes, &detect_exchange->results);

  return detect_exchange;
}

REGISTER_DETECT_METHOD(ssd, DetectSSD);
REGISTER_DETECT_METHOD(refinedet, DetectSSD);
REGISTER_DETECT_METHOD(sparsercnn, DetectSSD);
REGISTER_DETECT_METHOD(centernet, DetectSSD);

}  // namespace Algorithm
