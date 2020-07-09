#include "yolo_pelee.hpp"

namespace Algorithm {

void ResizeWithRatio(const cv::Mat& im_mat, cv::Mat& im_resize,
                     const cv::Size& size) {
  float r = std::min(size.height / static_cast<float>(im_mat.rows),
                     size.width / static_cast<float>(im_mat.cols));

  int im_r_h = static_cast<int>(im_mat.rows * r),
      im_r_w = static_cast<int>(im_mat.cols * r);
  int top = std::ceil((size.height - im_r_h) / 2.0);
  int bottom = std::floor((size.height - im_r_h) / 2.0);

  int left = std::ceil((size.width - im_r_w) / 2.0);
  int right = std::floor((size.width - im_r_w) / 2.0);

  cv::resize(im_mat, im_resize, cv::Size(im_r_w, im_r_h));
  cv::copyMakeBorder(im_resize, im_resize, top, bottom, left, right,
                     cv::BORDER_CONSTANT, cv::Scalar(103.53, 116.28, 123.675));
}

void YOLOPeleePipeLine::Run(const std::vector<const void*>& inputs,
                            std::vector<void*>& outputs,
                            std::shared_ptr<Profiler> profiler) {
  INJECT_PROFILER("PipeLine", profiler);

  CHECK_EQ(inputs.size(), NumInput());
  CHECK_EQ(outputs.size(), NumOutput());

  const auto& im_mat = *static_cast<const cv::Mat*>(inputs[0]);
  auto* data = static_cast<float*>(outputs[0]);

  CHECK(!im_mat.empty());
  CHECK_NOTNULL(data);

  int dst_spatial_dim = height_ * width_;

  float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr,
        *data_gray = nullptr;
  if (channel_ == 3 && flag_ == 0) {
    // Convert to RRRGGGBBB
    data_r = data;
    data_g = data + dst_spatial_dim;
    data_b = data + (dst_spatial_dim << 1);
  } else if (channel_ == 3 && flag_ == 1) {
    // Convert to BBBGGGRRR
    data_r = data + (dst_spatial_dim << 1);
    data_g = data + dst_spatial_dim;
    data_b = data;
  } else if (channel_ == 1) {
    // Convert to Gray
    data_gray = data;
  } else {
    LOG(FATAL) << "Unsupported flag " << flag_;
  }

  cv::Mat im_resize;
  if (resize_with_ratio_) {
    ResizeWithRatio(im_mat, im_resize, cv::Size(width_, height_));
  } else {
    cv::resize(im_mat, im_resize, cv::Size(width_, height_));
  }

  int dst_h = height_, dst_w = width_;
  if (transpose_) {
    cv::transpose(im_resize, im_resize);
    dst_h = width_, dst_w = height_;
  }

  int in_c = im_resize.channels();
  CHECK(in_c == 3 || in_c == 1);

  if (channel_ == 3) {
    CHECK_EQ(in_c, 3);
    for (int h = 0; h < dst_h; ++h) {
      const auto* data_src = im_resize.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_b++ = static_cast<float>(*data_src++);
        *data_g++ = static_cast<float>(*data_src++);
        *data_r++ = static_cast<float>(*data_src++);
      }
    }
  } else if (channel_ == 1) {
    if (in_c == 3) {
      cv::cvtColor(im_resize, im_resize, cv::COLOR_BGR2GRAY);
    }
    for (int h = 0; h < dst_h; ++h) {
      const auto* data_src = im_resize.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_gray++ = static_cast<float>(*data_src++);
      }
    }
  } else {
    LOG(FATAL) << "Unsupported flag " << flag_;
  }
}

DetectYOLOPelee::DetectYOLOPelee(const tron::MetaNetParam& meta_net_param,
                                 const Shadow::ArgumentHelper& arguments)
    : IDetectMethod(arguments) {
  net_.LoadXModel(meta_net_param.network(0), arguments);

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  if (net_.has_argument("out_blob")) {
    out_str_ = net_.get_repeated_argument<std::string>("out_blob");
  } else {
    out_str_ = net_.out_blob();
  }

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  threshold_ = net_.get_repeated_argument<float>("threshold");
  if (threshold_.empty()) {
    threshold_ = VecFloat(4, net_.get_single_argument<float>("threshold", 0.9));
  }
  CHECK_EQ(threshold_.size(), 4);

  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  num_classes_ = net_.get_single_argument<int>("num_classes", 80);
  version_ = net_.get_single_argument<int>("version", 3);
  masks_ = net_.get_repeated_argument<int>("masks");
  anchors_ = net_.get_repeated_argument<float>("anchors");
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);

  CHECK_EQ(out_str_.size(), masks_.size());

  pipeline_ = std::make_shared<YOLOPeleePipeLine>(in_c_, in_h_, in_w_,
                                                  is_bgr_ ? 1 : 0, 1);

  pipeline_->CreateThreadPool(
      arguments.GetSingleArgument<int>("max_pipeline_thread", 0));

  if (arguments.GetSingleArgument<bool>("device_input", false)) {
    device_data_ =
        allocator_->malloc(max_batch_size_ * in_num_ * sizeof(float), nullptr);
  }
}

void DetectYOLOPelee::Predict(const std::vector<cv::Mat>& im_mats,
                              std::vector<VecBoxF>* Gboxes) {
  Gboxes->clear();

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    in_data_.resize(batch * in_num_);
    for (int b = 0; b < batch; ++b) {
      std::vector<const void*> inputs = {&im_mats[count++]};
      std::vector<void*> outputs = {in_data_.data() + b * in_num_};
      if (pipeline_->CanRunAsync()) {
        pipeline_->RunAsync(inputs, outputs);
      } else {
        pipeline_->Run(inputs, outputs, profiler_);
      }
    }
    pipeline_->Sync();

    in_shape_[0] = batch;

    Process({{in_str_, in_data_.data()}}, {{in_str_, in_shape_}}, Gboxes);
  }

  CHECK_EQ(im_mats.size(), Gboxes->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    for (auto& box : Gboxes->at(n)) {
      float left = 0, top = 0, scale_w = 0, scale_h = 0,
            in_w_f = static_cast<float>(in_w_),
            in_h_f = static_cast<float>(in_h_);
      auto cols = static_cast<float>(im_mat.cols),
           rows = static_cast<float>(im_mat.rows);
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
    }
  }
}

void DetectYOLOPelee::Predict(const std::vector<cv::Mat>& im_mats,
                              const std::vector<void*>& im_data,
                              std::vector<VecBoxF>* Gboxes) {
  Gboxes->clear();

  CHECK_EQ(im_mats.size(), im_data.size());

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    for (int b = 0; b < batch; ++b) {
      CHECK_NOTNULL(device_data_);
      allocator_->copy(in_num_ * sizeof(float), im_data[count++],
                       static_cast<float*>(device_data_) + b * in_num_);
    }
    allocator_->synchronize();

    in_shape_[0] = batch;

    Process({{in_str_, device_data_}}, {{in_str_, in_shape_}}, Gboxes);
  }

  CHECK_EQ(im_mats.size(), Gboxes->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    for (auto& box : Gboxes->at(n)) {
      float left = 0, top = 0, scale_w = 0, scale_h = 0,
            in_w_f = static_cast<float>(in_w_),
            in_h_f = static_cast<float>(in_h_);
      auto cols = static_cast<float>(im_mat.cols),
           rows = static_cast<float>(im_mat.rows);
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
    }
  }
}

void DetectYOLOPelee::Process(const std::map<std::string, void*>& data_map,
                              const std::map<std::string, VecInt>& shape_map,
                              std::vector<VecBoxF>* Gboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  for (int b = 0; b < in_shape_[0]; ++b) {
    VecBoxF all_boxes;
    int start_index = 0;
    for (int n = 0; n < out_str_.size(); ++n) {
      const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_[n]);
      const auto* out_data = net_.GetBlobDataByName<float>(out_str_[n]);

      int out_num = 1;
      for (int d = 1; d < out_shape.size(); ++d) {
        out_num *= out_shape[d];
      }
      VecBoxF boxes;
      ConvertDetections(const_cast<float*>(out_data) + b * out_num,
                        &anchors_[start_index], masks_[n], out_shape[1],
                        out_shape[2], &boxes);
      all_boxes.insert(all_boxes.begin(), boxes.begin(), boxes.end());
      start_index += masks_[n] * 2;
    }
    Gboxes->push_back(std::move(Helper::NMS(all_boxes, nms_threshold_)));
  }
}

inline float activate(float x) { return 1.f / (1 + std::exp(-x)); }

inline void softmax(float* scores, int n) {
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

inline void ActivateSoftmaxPelee(int version, float* data, int classes,
                                 int num_km, int out_h, int out_w) {
  for (int n = 0; n < out_h * out_w * num_km; ++n) {
    int offset = n * (4 + 1 + classes);
    data[offset + 0] = activate(data[offset + 0]);
    data[offset + 1] = activate(data[offset + 1]);
    data[offset + 4] = activate(data[offset + 4]);
    if (version == 2) {
      softmax(data + offset + 5, classes);
    } else if (version == 3) {
      for (int c = 0; c < classes; ++c) {
        data[offset + 5 + c] = activate(data[offset + 5 + c]);
      }
    } else {
      LOG(FATAL) << "Unsupported yolo version " << version;
    }
  }
}

inline void ConvertBoxesPelee(int version, const float* data,
                              const float* biases, int classes, int num_km,
                              int in_h, int in_w, int out_h, int out_w,
                              std::vector<float> threshold, VecBoxF* boxes) {
  boxes->clear();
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
      float x = (data[offset + 0] + col) / out_w;
      float y = (data[offset + 1] + row) / out_h;
      float w = std::exp(data[offset + 2]) * biases[2 * k] / out_w;
      float h = std::exp(data[offset + 3]) * biases[2 * k + 1] / out_h;

      if (version == 3) {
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
      boxes->push_back(box);
    }
  }
}

void DetectYOLOPelee::ConvertDetections(float* data, const float* biases,
                                        const int num_km_, int out_h, int out_w,
                                        VecBoxF* boxes) {
  ActivateSoftmaxPelee(version_, data, num_classes_, num_km_, out_h, out_w);
  ConvertBoxesPelee(version_, data, biases, num_classes_, num_km_, in_h_, in_w_,
                    out_h, out_w, threshold_, boxes);
}

REGISTER_DETECT_METHOD(yolo_pelee, DetectYOLOPelee);

}  // namespace Algorithm
