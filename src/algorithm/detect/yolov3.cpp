#include "yolov3.hpp"

namespace Algorithm {

class OpenCVYOLOV3PipeLine : public IPipeLine {
 public:
  explicit OpenCVYOLOV3PipeLine(const Argument& argument) {
    const auto& in_shape = argument.GetRepeatedArgument<int>("in_shape");
    height_ = in_shape[2], width_ = in_shape[3];
    keep_ratio_ = argument.GetSingleArgument<bool>("keep_ratio", false);
    is_bgr_ = argument.GetSingleArgument<bool>("is_bgr", true);
    padding_value_ = argument.GetRepeatedArgument<float>(
        "padding_value", {103.53, 116.28, 123.675});
  }

  std::string Name() const override { return "OpenCVYOLOV3PipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const cv::Mat*>(inputs[0]);
    auto& im_dst = *static_cast<cv::Mat*>(outputs[0]);

    CHECK(!im_src.empty());
    CHECK(im_src.channels() == 3 || im_src.channels() == 1);

    if (keep_ratio_) {
      float r = std::min(height_ / static_cast<float>(im_src.rows),
                         width_ / static_cast<float>(im_src.cols));

      int im_r_h = static_cast<int>(im_src.rows * r),
          im_r_w = static_cast<int>(im_src.cols * r);
      int top = std::ceil((height_ - im_r_h) / 2.0);
      int bottom = std::floor((height_ - im_r_h) / 2.0);

      int left = std::ceil((width_ - im_r_w) / 2.0);
      int right = std::floor((width_ - im_r_w) / 2.0);

      cv::resize(im_src, im_dst, cv::Size(im_r_w, im_r_h));
      cv::copyMakeBorder(
          im_dst, im_dst, top, bottom, left, right, cv::BORDER_CONSTANT,
          cv::Scalar(padding_value_[0], padding_value_[1], padding_value_[2]));
    } else {
      cv::resize(im_src, im_dst, cv::Size(width_, height_));
    }

    if (!is_bgr_ && im_src.channels() == 3) {
      cv::cvtColor(im_dst, im_dst, cv::COLOR_BGR2RGB);
    }
  }

 private:
  int height_, width_;
  bool keep_ratio_, is_bgr_;
  VecFloat padding_value_;
};

REGISTER_PIPELINE(OpenCVYOLOV3PipeLine, OpenCVYOLOV3PipeLine);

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
                          net_.get_single_argument<float>("threshold", 0.9));
  }
  CHECK_EQ(threshold_.size(), num_classes_);

  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  output_max_score_ = net_.get_single_argument<bool>("output_max_score", true);
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", true);
  padding_value_ = net_.get_repeated_argument<float>("padding_value",
                                                     {103.53, 116.28, 123.675});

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

void DetectYOLOV3::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectYOLOV3::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectYOLOV3::Process(const std::map<std::string, void*>& data_map,
                           const std::map<std::string, VecInt>& shape_map,
                           std::vector<VecBoxF>* Gboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], num_priors = out_shape[1], num_data = out_shape[2];

  CHECK_EQ(num_data, output_max_score_ ? 6 : (4 + num_classes_));

  for (int b = 0; b < batch; ++b) {
    VecBoxF boxes;
    for (int n = 0; n < num_priors; ++n, out_data += num_data) {
      if (output_max_score_) {
        int label = static_cast<int>(out_data[0]);
        float score = out_data[1];
        if (score > threshold_[label]) {
          float x = out_data[2], y = out_data[3], w = out_data[4] / in_w_,
                h = out_data[5] / in_h_;
          BoxF box{};
          box.label = label;
          box.score = score;
          box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
          box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
          box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
          box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
          boxes.push_back(box);
        }
      } else {
        float x = out_data[0], y = out_data[1], w = out_data[2] / in_w_,
              h = out_data[3] / in_h_;
        for (int c = 0; c < num_classes_; ++c) {
          float score = out_data[4 + c];
          if (score > threshold_[c]) {
            BoxF box{};
            box.label = c;
            box.score = score;
            box.xmin = Util::constrain(0.f, 1.f, x - w / 2);
            box.ymin = Util::constrain(0.f, 1.f, y - h / 2);
            box.xmax = Util::constrain(0.f, 1.f, x + w / 2);
            box.ymax = Util::constrain(0.f, 1.f, y + h / 2);
            boxes.push_back(box);
          }
        }
      }
    }
    Gboxes->push_back(std::move(Helper::NMS(boxes, nms_threshold_)));
  }
}

REGISTER_DETECT_METHOD(yolov3, DetectYOLOV3);

}  // namespace Algorithm
