#include "yolo.hpp"

namespace Algorithm {

DetectYOLO::DetectYOLO(const tron::MetaNetParam& meta_net_param,
                       const Argument& argument)
    : IDetectMethod(argument) {
  net_.LoadXModel(ParamToBuffer(meta_net_param.network(0)),
                  GetArgument(argument));

  const auto& inputs = net_.Inputs();
  CHECK_EQ(inputs.size(), 1);
  in_str_ = inputs[0];

  out_str_ = net_.Outputs();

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
        num_classes_, argument_.GetSingleArgument<float>("threshold", 0.3f));
  }
  nms_threshold_ = argument_.GetSingleArgument<float>("nms_threshold", 0.3f);
  version_ = argument_.GetSingleArgument<int>("version", 5);
  masks_ = argument_.GetRepeatedArgument<int>("masks");
  anchors_ = argument_.GetRepeatedArgument<float>("anchors");
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", false);
  keep_ratio_ = argument_.GetSingleArgument<bool>("keep_ratio", true);
  align_center_ = argument_.GetSingleArgument<bool>("align_center", true);
  if (version_ == 5) {
    padding_value_ = argument_.GetRepeatedArgument<float>(
        "padding_value", {114.f, 114.f, 114.f});
  } else {
    padding_value_ = argument_.GetRepeatedArgument<float>(
        "padding_value", {103.53f, 116.28f, 123.675f});
  }

  left_alignment_ = argument.GetSingleArgument<int>("left_alignment", 1);

  CHECK_EQ(threshold_.size(), num_classes_);
  CHECK_EQ(out_str_.size(), masks_.size());
  CHECK_EQ(anchors_.size(),
           2 * std::accumulate(masks_.begin(), masks_.end(), 0));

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

void DetectYOLO::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectYOLO::Predict(const std::vector<cv::Mat>& im_mats,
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
void DetectYOLO::Predict(const std::vector<sm_image>& im_srcs,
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

void DetectYOLO::Process(const std::map<std::string, void*>& data_map,
                         const std::map<std::string, VecInt>& shape_map,
                         std::vector<VecBoxF>* Bboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Run(ConvertDataMap(data_map), shape_map);
  profiler_->toc("Forward");

  std::vector<const float*> out_data;
  std::vector<VecInt> out_shape;
  for (const auto& out_str : out_str_) {
    out_data.push_back(net_.GetBlobDataByName<float>(out_str));
    out_shape.push_back(net_.GetBlobShapeByName(out_str));
  }

  Bboxes->resize(in_shape_[0]);

  auto func = [&](int b) {
    VecBoxF boxes;
    const auto* anchors_ptr = anchors_.data();
    for (int n = 0; n < out_data.size(); ++n) {
      const auto& shape = out_shape[n];
      CHECK_EQ(shape.size(), 4);
      CHECK_EQ(shape[0], in_shape_[0]);
      int out_num = std::accumulate(shape.begin() + 1, shape.end(), 1,
                                    std::multiplies<>());
      ConvertDetections(const_cast<float*>(out_data[n]) + b * out_num,
                        anchors_ptr, masks_[n], shape[1], shape[2], &boxes);
      anchors_ptr += 2 * masks_[n];
    }
    Bboxes->at(b) = std::move(Helper::NMS(boxes, nms_threshold_));
  };

  parallel_->Run(0, in_shape_[0], 1, func);
}

void DetectYOLO::AmendBoxes(const VecSizeI& im_sizes,
                            std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_sizes.size(), Gboxes->size());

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

namespace {

float activate(float x) { return 1.f / (1 + std::exp(-x)); }

void softmax(float* scores, int n) {
  float largest = -FLT_MAX;
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    if (scores[i] > largest) largest = scores[i];
  }
  for (int i = 0; i < n; ++i) {
    float e = std::exp(scores[i] - largest);
    sum += e;
    scores[i] = e;
  }
  for (int i = 0; i < n; ++i) {
    scores[i] /= sum;
  }
}

void ActivateSoftmax(int version, float* data, int classes, int num_km,
                     int out_h, int out_w) {
  for (int n = 0; n < out_h * out_w * num_km; ++n) {
    int offset = n * (4 + 1 + classes);
    data[offset + 0] = activate(data[offset + 0]);
    data[offset + 1] = activate(data[offset + 1]);
    if (version == 5) {
      data[offset + 2] = activate(data[offset + 2]);
      data[offset + 3] = activate(data[offset + 3]);
    }
    data[offset + 4] = activate(data[offset + 4]);
    if (version == 2) {
      softmax(data + offset + 5, classes);
    } else if (version == 3 || version == 5) {
      for (int c = 0; c < classes; ++c) {
        data[offset + 5 + c] = activate(data[offset + 5 + c]);
      }
    } else {
      LOG(FATAL) << "Unsupported yolo version " << version;
    }
  }
}

void ConvertBoxes(int version, const float* data, const float* biases,
                  int classes, int num_km, int in_h, int in_w, int out_h,
                  int out_w, const VecFloat& threshold, VecBoxF* boxes) {
  for (int n = 0; n < out_h * out_w * num_km; ++n) {
    int s = n / num_km, k = n % num_km;
    int row = s / out_w, col = s % out_w;
    int offset = n * (4 + 1 + classes);

    float max_score = -1;
    int max_index = -1;
    float scale = data[offset + 4];
    for (int c = 0; c < classes; ++c) {
      float score = scale * data[offset + 5 + c];
      if (score > max_score) {
        max_score = score;
        max_index = c;
      }
    }
    if (max_score > threshold[max_index]) {
      float x, y, w, h;
      if (version == 5) {
        x = (data[offset + 0] * 2.f - 0.5f + col) / out_w;
        y = (data[offset + 1] * 2.f - 0.5f + row) / out_h;
        w = 4 * data[offset + 2] * data[offset + 2] * biases[2 * k] / out_w;
        h = 4 * data[offset + 3] * data[offset + 3] * biases[2 * k + 1] / out_h;
      } else {
        x = (data[offset + 0] + col) / out_w;
        y = (data[offset + 1] + row) / out_h;
        w = std::exp(data[offset + 2]) * biases[2 * k] / out_w;
        h = std::exp(data[offset + 3]) * biases[2 * k + 1] / out_h;
      }
      if (version == 3 || version == 5) {
        w = w * out_w / in_w;
        h = h * out_h / in_h;
      }

      BoxF box;
      box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
      box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
      box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
      box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
      box.score = max_score;
      box.label = max_index;
      boxes->push_back(std::move(box));
    }
  }
}

}  // namespace

void DetectYOLO::ConvertDetections(float* data, const float* biases, int num_km,
                                   int out_h, int out_w, VecBoxF* boxes) {
  ActivateSoftmax(version_, data, num_classes_, num_km, out_h, out_w);
  ConvertBoxes(version_, data, biases, num_classes_, num_km, in_h_, in_w_,
               out_h, out_w, threshold_, boxes);
}

iexchange_sp DetectYOLO::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  for (const auto& out_str : out_str_) {
    const auto& shape = net_.GetBlobShapeByName(out_str);
    auto count =
        std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
    auto data = net_.GetBlobDataByName<float>(out_str);
    exchange->out_data_map.insert({out_str, VecFloat(data, data + count)});
    exchange->out_shape_map.insert({out_str, shape});
  }

  return exchange;
}

iexchange_sp DetectYOLO::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  std::vector<const float*> out_data;
  std::vector<VecInt> out_shape;
  for (const auto& out_str : out_str_) {
    out_data.push_back(exchange->out_data_map[out_str].data());
    out_shape.push_back(exchange->out_shape_map[out_str]);
  }

  auto callback_exchange =
      std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto detect_exchange = std::make_shared<DetectExchange>(callback_exchange);

  detect_exchange->results.resize(detect_exchange->batch_size);

  auto func = [&](int b) {
    VecBoxF boxes;
    const auto* anchors_ptr = anchors_.data();
    for (int n = 0; n < out_data.size(); ++n) {
      const auto& shape = out_shape[n];
      CHECK_EQ(shape.size(), 4);
      CHECK_EQ(shape[0], in_shape_[0]);
      int out_num = std::accumulate(shape.begin() + 1, shape.end(), 1,
                                    std::multiplies<>());
      ConvertDetections(const_cast<float*>(out_data[n]) + b * out_num,
                        anchors_ptr, masks_[n], shape[1], shape[2], &boxes);
      anchors_ptr += 2 * masks_[n];
    }
    detect_exchange->results[b] = std::move(Helper::NMS(boxes, nms_threshold_));
  };

  parallel_->Run(0, detect_exchange->batch_size, 1, func);

  AmendBoxes(detect_exchange->im_sizes, &detect_exchange->results);

  return detect_exchange;
}

REGISTER_DETECT_METHOD(yolo_pelee, DetectYOLO);
REGISTER_DETECT_METHOD(yolov5, DetectYOLO);

}  // namespace Algorithm
