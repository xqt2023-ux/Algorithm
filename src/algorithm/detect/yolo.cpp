#include "yolo.hpp"

namespace Algorithm {

DetectYOLO::DetectYOLO(const tron::MetaNetParam& meta_net_param,
                       const Argument& argument)
    : IDetectMethod(argument) {
  net_.LoadXModel(meta_net_param.network(0), GetArgumentHelper(argument));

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

  num_classes_ = net_.get_single_argument<int>("num_classes", 80);
  threshold_ = net_.get_repeated_argument<float>("threshold");
  if (threshold_.empty()) {
    threshold_ = VecFloat(num_classes_,
                          net_.get_single_argument<float>("threshold", 0.3));
  }
  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  version_ = net_.get_single_argument<int>("version", 5);
  masks_ = net_.get_repeated_argument<int>("masks");
  anchors_ = net_.get_repeated_argument<float>("anchors");
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", true);
  align_center_ = net_.get_single_argument<bool>("align_center", true);
  if (version_ == 5) {
    padding_value_ = net_.get_repeated_argument<float>("padding_value",
                                                       {114.0, 114.0, 114.0});
  } else {
    padding_value_ = net_.get_repeated_argument<float>(
        "padding_value", {103.53, 116.28, 123.675});
  }

  CHECK_EQ(threshold_.size(), num_classes_);
  CHECK_EQ(out_str_.size(), masks_.size());
  CHECK_EQ(anchors_.size(),
           2 * std::accumulate(masks_.begin(), masks_.end(), 0));

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddSingleArgument<bool>("align_center", align_center_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
  SetSMCVPipeLine(CreatePipeLine("SMCVResizePipeLine", pipeline_argument));

  if (argument.GetSingleArgument<bool>("device_input", false)) {
    device_data_ = AllocateData(max_batch_size_ * in_num_ * sizeof(float));
  }
}

void DetectYOLO::Predict(const std::vector<cv::Mat>& im_mats,
                         std::vector<VecBoxF>* Gboxes) {
  in_data_.resize(im_mats.size() * in_num_);
  for (int n = 0; n < im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          ocv_pipeline_->Run({&im_mat}, {&im_dst});
          RunOpenCVConvert({&im_dst}, {data});
        },
        im_mats[n], in_data_.data() + n * in_num_);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, in_data_.data() + count * in_num_}},
            {{in_str_, in_shape_}}, Gboxes);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_mats, Gboxes);
}

void DetectYOLO::Predict(const std::vector<cv::Mat>& im_mats,
                         const std::vector<void*>& im_data,
                         std::vector<VecBoxF>* Gboxes) {
  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    for (int b = 0; b < batch; ++b) {
      CHECK_NOTNULL(device_data_);
      allocator_->copy(in_num_ * sizeof(float), im_data[count++],
                       static_cast<float*>(device_data_.get()) + b * in_num_);
    }
    allocator_->synchronize();
    in_shape_[0] = batch;
    Process({{in_str_, device_data_.get()}}, {{in_str_, in_shape_}}, Gboxes);
  }

  AmendBoxes(im_mats, Gboxes);
}

void DetectYOLO::Predict(const std::vector<sm_image>& im_srcs,
                         std::vector<VecBoxF>* Gboxes) {
  in_data_.resize(im_srcs.size() * in_num_);
  for (int n = 0; n < im_srcs.size(); ++n) {
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          smcv_pipeline_->Run({&im_src}, {data});
        },
        im_srcs[n], in_data_.data() + n * in_num_);
  }

  int count = 0;
  while (count < im_srcs.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, in_data_.data() + count * in_num_}},
            {{in_str_, in_shape_}}, Gboxes);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_srcs, Gboxes);
}

void DetectYOLO::Process(const std::map<std::string, void*>& data_map,
                         const std::map<std::string, VecInt>& shape_map,
                         std::vector<VecBoxF>* Gboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  for (int b = 0; b < in_shape_[0]; ++b) {
    VecBoxF all_boxes;
    const auto* anchors_ptr = anchors_.data();
    for (int n = 0; n < out_str_.size(); ++n) {
      const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_[n]);
      const auto* out_data = net_.GetBlobDataByName<float>(out_str_[n]);

      int out_num = std::accumulate(out_shape.begin() + 1, out_shape.end(), 1,
                                    std::multiplies<int>());

      VecBoxF boxes;
      ConvertDetections(const_cast<float*>(out_data) + b * out_num, anchors_ptr,
                        masks_[n], out_shape[1], out_shape[2], &boxes);
      all_boxes.insert(all_boxes.end(), boxes.begin(), boxes.end());

      anchors_ptr += 2 * masks_[n];
    }
    Gboxes->push_back(Helper::NMS(all_boxes, nms_threshold_));
  }
}

void DetectYOLO::AmendBoxes(const std::vector<cv::Mat>& im_mats,
                            std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_mats.size(), Gboxes->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    for (auto& box : Gboxes->at(n)) {
      if (keep_ratio_) {
        float r = std::min(in_h_ / static_cast<float>(im_mat.rows),
                           in_w_ / static_cast<float>(im_mat.cols));
        int im_r_h = static_cast<int>(std::round(im_mat.rows * r)),
            im_r_w = static_cast<int>(std::round(im_mat.cols * r));
        int pad_h = in_h_ - im_r_h, pad_w = in_w_ - im_r_w;
        int top = align_center_ ? (pad_h - pad_h / 2) : 0,
            left = align_center_ ? (pad_w - pad_w / 2) : 0;
        box.xmin = (box.xmin * in_w_ - left) / r;
        box.xmax = (box.xmax * in_w_ - left) / r;
        box.ymin = (box.ymin * in_h_ - top) / r;
        box.ymax = (box.ymax * in_h_ - top) / r;
      } else {
        box.xmin *= im_mat.cols;
        box.xmax *= im_mat.cols;
        box.ymin *= im_mat.rows;
        box.ymax *= im_mat.rows;
      }
    }
  }
}

void DetectYOLO::AmendBoxes(const std::vector<sm_image>& im_srcs,
                            std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_srcs.size(), Gboxes->size());

  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    for (auto& box : Gboxes->at(n)) {
      if (keep_ratio_) {
        float r = std::min(in_h_ / static_cast<float>(im_src.height),
                           in_w_ / static_cast<float>(im_src.width));
        int im_r_h = static_cast<int>(im_src.height * r),
            im_r_w = static_cast<int>(im_src.width * r);
        int pad_h = in_h_ - im_r_h, pad_w = in_w_ - im_r_w;
        int top = align_center_ ? (pad_h - pad_h / 2) : 0,
            left = align_center_ ? (pad_w - pad_w / 2) : 0;
        box.xmin = (box.xmin * in_w_ - left) / r;
        box.xmax = (box.xmax * in_w_ - left) / r;
        box.ymin = (box.ymin * in_h_ - top) / r;
        box.ymax = (box.ymax * in_h_ - top) / r;
      } else {
        box.xmin *= im_src.width;
        box.xmax *= im_src.width;
        box.ymin *= im_src.height;
        box.ymax *= im_src.height;
      }
    }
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

inline void ActivateSoftmax(int version, float* data, int classes, int num_km,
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

inline void ConvertBoxes(int version, const float* data, const float* biases,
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
      boxes->push_back(box);
    }
  }
}

void DetectYOLO::ConvertDetections(float* data, const float* biases, int num_km,
                                   int out_h, int out_w, VecBoxF* boxes) {
  ActivateSoftmax(version_, data, num_classes_, num_km, out_h, out_w);
  ConvertBoxes(version_, data, biases, num_classes_, num_km, in_h_, in_w_,
               out_h, out_w, threshold_, boxes);
}

REGISTER_DETECT_METHOD(yolo_pelee, DetectYOLO);
REGISTER_DETECT_METHOD(yolov5, DetectYOLO);

}  // namespace Algorithm
