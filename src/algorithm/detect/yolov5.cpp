//
// Created by yankai on 2020/9/28.
//

#include "yolov5.hpp"

namespace Algorithm {

DetectYOLOV5::DetectYOLOV5(const tron::MetaNetParam& meta_net_param,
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

  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  num_classes_ = net_.get_single_argument<int>("num_classes", 80);
  version_ = net_.get_single_argument<int>("version", 3);
  masks_ = net_.get_repeated_argument<int>("masks");
  anchors_ = net_.get_repeated_argument<float>("anchors");
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", true);
  padding_value_ =
      net_.get_repeated_argument<float>("padding_value", {114.0, 114.0, 114.0});
  CHECK_EQ(out_str_.size(), masks_.size());

  threshold_ = net_.get_repeated_argument<float>("threshold");
  if (threshold_.empty()) {
    threshold_ = VecFloat(num_classes_,
                          net_.get_single_argument<float>("threshold", 0.3));
  }
  CHECK_EQ(threshold_.size(), num_classes_);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);

  SetOpenCVPipeLine(CreatePipeLine("OpenCVYOLOV3PipeLine", pipeline_argument));

  if (argument.GetSingleArgument<bool>("device_input", false)) {
    device_data_ =
        allocator_->malloc(max_batch_size_ * in_num_ * sizeof(float), nullptr);
  }
}

void DetectYOLOV5::Predict(const std::vector<cv::Mat>& im_mats,
                           std::vector<VecBoxF>* Gboxes) {
  Gboxes->clear();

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

  CHECK_EQ(im_mats.size(), Gboxes->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    for (auto& box : Gboxes->at(n)) {
      if (keep_ratio_) {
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
      } else {
        box.xmin *= im_mat.cols;
        box.xmax *= im_mat.cols;
        box.ymin *= im_mat.rows;
        box.ymax *= im_mat.rows;
      }
    }
  }
}

void DetectYOLOV5::Predict(const std::vector<cv::Mat>& im_mats,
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
      if (keep_ratio_) {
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
      } else {
        box.xmin *= im_mat.cols;
        box.xmax *= im_mat.cols;
        box.ymin *= im_mat.rows;
        box.ymax *= im_mat.rows;
      }
    }
  }
}

void DetectYOLOV5::Process(const std::map<std::string, void*>& data_map,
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

inline void ActivateSoftmaxYolov5(int version, float* data, int classes,
                                  int num_km, int out_h, int out_w) {
  for (int n = 0; n < out_h * out_w * num_km; ++n) {
    int offset = n * (4 + 1 + classes);
    data[offset + 0] = activate(data[offset + 0]);
    data[offset + 1] = activate(data[offset + 1]);
    data[offset + 2] = activate(data[offset + 2]);
    data[offset + 3] = activate(data[offset + 3]);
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

inline void ConvertBoxesYolov5(int version, const float* data,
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
      float x = (data[offset + 0] * 2 - 0.5 + col) / out_w;
      float y = (data[offset + 1] * 2 - 0.5 + row) / out_h;
      float w = (2 * data[offset + 2]) * (2 * data[offset + 2]) *
                biases[2 * k] / out_w;
      float h = (2 * data[offset + 3]) * (2 * data[offset + 3]) *
                biases[2 * k + 1] / out_h;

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

void DetectYOLOV5::ConvertDetections(float* data, const float* biases,
                                     const int num_km_, int out_h, int out_w,
                                     VecBoxF* boxes) {
  ActivateSoftmaxYolov5(version_, data, num_classes_, num_km_, out_h, out_w);
  ConvertBoxesYolov5(version_, data, biases, num_classes_, num_km_, in_h_,
                     in_w_, out_h, out_w, threshold_, boxes);
}

REGISTER_DETECT_METHOD(yolov5, DetectYOLOV5);

}  // namespace Algorithm
