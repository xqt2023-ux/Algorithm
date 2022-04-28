#include "yolov3.hpp"

namespace Algorithm {

DetectYOLOV3::DetectYOLOV3(const tron::MetaNetParam& meta_net_param,
                           const Argument& argument)
    : IDetectMethod(argument) {
  net_.LoadXModel(meta_net_param.network(0), GetArgumentHelper(argument));

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  const auto& out_blob = net_.out_blob();
  CHECK_GE(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];

  in_num_ = in_c_ * in_h_ * in_w_;

  num_classes_ = net_.get_single_argument<int>("num_classes", 80);

  threshold_ = net_.get_repeated_argument<float>("threshold");
  if (threshold_.empty()) {
    threshold_ = VecFloat(num_classes_,
                          net_.get_single_argument<float>("threshold", 0.9f));
  }
  CHECK_EQ(threshold_.size(), num_classes_);

  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3f);
  output_max_score_ = net_.get_single_argument<bool>("output_max_score", true);
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", true);
  padding_value_ = net_.get_repeated_argument<float>(
      "padding_value", {103.53f, 116.28f, 123.675f});

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  SetSMCVPipeLine(CreatePipeLine(pipeline_type_, pipeline_argument));
#endif
}

void DetectYOLOV3::Predict(const std::vector<cv::Mat>& im_mats,
                           std::vector<VecBoxF>* Gboxes) {
  auto in_data = AllocateData<float>(im_mats.size() * in_num_);

  VecSizeI im_sizes;
  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          ocv_pipeline_->Run({&im_mat}, {&im_dst});
          RunOpenCVConvert({&im_dst}, {data});
        },
        im_mat, static_cast<float*>(in_data.get()) + n * in_num_);
    im_sizes.emplace_back(im_mat.cols, im_mat.rows);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<VecBoxF> Bboxes;
    Process({{in_str_, static_cast<float*>(in_data.get()) + count * in_num_}},
            {{in_str_, in_shape_}}, &Bboxes);
    Gboxes->insert(Gboxes->end(), Bboxes.begin(), Bboxes.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_sizes, Gboxes);
}

void DetectYOLOV3::Predict(const std::vector<cv::Mat>& im_mats,
                           const std::vector<void*>& im_data,
                           std::vector<VecBoxF>* Gboxes) {
  auto in_data = AllocateData<float>(max_batch_size_ * in_num_);

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  VecSizeI im_sizes;
  for (auto batch : batch_sizes) {
    for (int b = 0; b < batch; ++b) {
      im_sizes.emplace_back(im_mats[count].cols, im_mats[count].rows);
      context_->allocator()->copy(
          in_num_ * sizeof(float), im_data[count++],
          static_cast<float*>(in_data.get()) + b * in_num_);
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
void DetectYOLOV3::Predict(const std::vector<sm_image>& im_srcs,
                           std::vector<VecBoxF>* Gboxes) {
  auto in_data = AllocateData<float>(im_srcs.size() * in_num_);

  VecSizeI im_sizes;
  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          smcv_pipeline_->Run({&im_src, context_.get()}, {data});
        },
        im_src, static_cast<float*>(in_data.get()) + n * in_num_);
    im_sizes.emplace_back(im_src.width, im_src.height);
  }

  int count = 0;
  while (count < im_srcs.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<VecBoxF> Bboxes;
    Process({{in_str_, static_cast<float*>(in_data.get()) + count * in_num_}},
            {{in_str_, in_shape_}}, &Bboxes);
    Gboxes->insert(Gboxes->end(), Bboxes.begin(), Bboxes.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_sizes, Gboxes);
}
#endif

void DetectYOLOV3::Process(const std::map<std::string, void*>& data_map,
                           const std::map<std::string, VecInt>& shape_map,
                           std::vector<VecBoxF>* Bboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], num_priors = out_shape[1], num_data = out_shape[2];

  CHECK_EQ(num_data, output_max_score_ ? 6 : (4 + num_classes_));

  Bboxes->resize(batch);

  auto func = [&](int b) {
    VecBoxF boxes;
    const auto* out_data_ptr = out_data + b * num_priors * num_data;
    for (int n = 0; n < num_priors; ++n, out_data_ptr += num_data) {
      if (output_max_score_) {
        int label = static_cast<int>(out_data_ptr[0]);
        float score = out_data_ptr[1];
        if (score > threshold_[label]) {
          float x = out_data_ptr[2], y = out_data_ptr[3],
                w = out_data_ptr[4] / in_w_, h = out_data_ptr[5] / in_h_;
          BoxF box{};
          box.label = label;
          box.score = score;
          box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
          box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
          box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
          box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
          boxes.push_back(std::move(box));
        }
      } else {
        float x = out_data_ptr[0], y = out_data_ptr[1],
              w = out_data_ptr[2] / in_w_, h = out_data_ptr[3] / in_h_;
        for (int c = 0; c < num_classes_; ++c) {
          float score = out_data_ptr[4 + c];
          if (score > threshold_[c]) {
            BoxF box{};
            box.label = c;
            box.score = score;
            box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
            box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
            box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
            box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
            boxes.push_back(std::move(box));
          }
        }
      }
    }
    Bboxes->at(b) = std::move(Helper::NMS(boxes, nms_threshold_));
  };

  parallel_->Run(0, batch, 1, func);
}

void DetectYOLOV3::AmendBoxes(const VecSizeI& im_sizes,
                              std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_sizes.size(), Gboxes->size());

  for (int n = 0; n < im_sizes.size(); ++n) {
    const auto& im_size = im_sizes[n];
    for (auto& box : Gboxes->at(n)) {
      if (keep_ratio_) {
        float left = 0, top = 0, scale_w = 0, scale_h = 0,
              in_w_f = static_cast<float>(in_w_),
              in_h_f = static_cast<float>(in_h_);
        auto cols = static_cast<float>(im_size.w),
             rows = static_cast<float>(im_size.h);
        float w_div_h = cols / rows;
        float resize_scale = in_w_f / in_h_f;
        if (w_div_h <= resize_scale) {
          left = std::round((rows * in_w_f - cols * in_h_f) / (2 * in_h_f));
          scale_w = cols + 2 * left;
          scale_h = rows;
        } else {
          top = std::round((cols * in_h_f - rows * in_w_f) / (2 * in_w_f));
          scale_w = cols;
          scale_h = rows + 2 * top;
        }
        box.xmin *= scale_w;
        box.xmax *= scale_w;
        box.ymin *= scale_h;
        box.ymax *= scale_h;
        box.xmin -= left;
        box.xmax -= left;
        box.ymin -= top;
        box.ymax -= top;
      } else {
        box.xmin *= im_size.w;
        box.xmax *= im_size.w;
        box.ymin *= im_size.h;
        box.ymax *= im_size.h;
      }
    }
  }
}

iexchange_sp DetectYOLOV3::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Forward(exchange->in_data_map, exchange->in_shape_map);

  const auto& shape = net_.GetBlobShapeByName<float>(out_str_);
  auto count =
      std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
  auto data = net_.GetBlobDataByName<float>(out_str_);
  exchange->out_data_map.insert({out_str_, VecFloat(data, data + count)});
  exchange->out_shape_map.insert({out_str_, shape});

  return exchange;
}

iexchange_sp DetectYOLOV3::PostProcess(const iexchange_sp& exchange) {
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
        float score = out_data_ptr[1];
        if (score > threshold_[label]) {
          float x = out_data_ptr[2], y = out_data_ptr[3],
                w = out_data_ptr[4] / in_w_, h = out_data_ptr[5] / in_h_;
          BoxF box{};
          box.label = label;
          box.score = score;
          box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
          box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
          box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
          box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
          boxes.push_back(std::move(box));
        }
      } else {
        float x = out_data_ptr[0], y = out_data_ptr[1],
              w = out_data_ptr[2] / in_w_, h = out_data_ptr[3] / in_h_;
        for (int c = 0; c < num_classes_; ++c) {
          float score = out_data_ptr[4 + c];
          if (score > threshold_[c]) {
            BoxF box{};
            box.label = c;
            box.score = score;
            box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
            box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
            box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
            box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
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

REGISTER_DETECT_METHOD(yolov3, DetectYOLOV3);

}  // namespace Algorithm
