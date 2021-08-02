#include "fcos.hpp"

namespace Algorithm {

DetectFcos::DetectFcos(const tron::MetaNetParam& meta_net_param,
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
                          net_.get_single_argument<float>("threshold", 0.15));
  }
  CHECK_EQ(threshold_.size(), num_classes_);

  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", true);
  align_center_ = net_.get_single_argument<bool>("align_center", true);
  padding_value_ = net_.get_repeated_argument<float>("padding_value",
                                                     {103.53, 116.28, 123.675});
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

void DetectFcos::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectFcos::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectFcos::Predict(const std::vector<sm_image>& im_srcs,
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

void DetectFcos::Process(const std::map<std::string, void*>& data_map,
                         const std::map<std::string, VecInt>& shape_map,
                         std::vector<VecBoxF>* Gboxes) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], num_priors = out_shape[1], num_data = out_shape[2];

  CHECK_EQ(num_data, 5 + num_classes_);

  for (int b = 0; b < batch; ++b) {
    VecBoxF boxes;
    for (int n = 0; n < num_priors; ++n, out_data += num_data) {
      float x = out_data[0], y = out_data[1], w = out_data[2], h = out_data[3],
            centerness = out_data[4];
      for (int c = 0; c < num_classes_; ++c) {
        float score = centerness * out_data[5 + c];
        if (score > threshold_[c]) {
          BoxF box{};
          box.label = c;
          box.score = score;
          box.xmin = x - w / 2;
          box.ymin = y - h / 2;
          box.xmax = x + w / 2;
          box.ymax = y + h / 2;
          boxes.push_back(box);
        }
      }
    }
    Gboxes->push_back(Helper::NMS(boxes, nms_threshold_));
  }
}

void DetectFcos::AmendBoxes(const std::vector<cv::Mat>& im_mats,
                            std::vector<VecBoxF>* Gboxes) const {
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
          left =
              align_center_
                  ? std::round((rows * in_w_f - cols * in_h_f) / (2 * in_h_f))
                  : 0;
          scale_w =
              align_center_ ? (cols + 2 * left) : (rows * in_w_f) / in_h_f;
          scale_h = rows;
        } else {
          top = align_center_
                    ? std::round((cols * in_h_f - rows * in_w_f) / (2 * in_w_f))
                    : 0;
          scale_w = cols;
          scale_h = align_center_ ? (rows + 2 * top) : (cols * in_h_f) / in_w_f;
        }
        box.xmin *= scale_w / (in_w_ * 1.0);
        box.xmax *= scale_w / (in_w_ * 1.0);
        box.ymin *= scale_h / (in_h_ * 1.0);
        box.ymax *= scale_h / (in_h_ * 1.0);
        box.xmin -= left;
        box.xmax -= left;
        box.ymin -= top;
        box.ymax -= top;
      } else {
        box.xmin *= im_mat.cols / (in_w_ * 1.0);
        box.xmax *= im_mat.cols / (in_w_ * 1.0);
        box.ymin *= im_mat.rows / (in_h_ * 1.0);
        box.ymax *= im_mat.rows / (in_h_ * 1.0);
      }
    }
  }
}

void DetectFcos::AmendBoxes(const std::vector<sm_image>& im_srcs,
                            std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_srcs.size(), Gboxes->size());

  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    for (auto& box : Gboxes->at(n)) {
      if (keep_ratio_) {
        float left = 0, top = 0, scale_w = 0, scale_h = 0,
              in_w_f = static_cast<float>(in_w_),
              in_h_f = static_cast<float>(in_h_);
        auto cols = static_cast<float>(im_src.width),
             rows = static_cast<float>(im_src.height);
        float w_div_h = cols / rows;
        float resize_scale = in_w_f / in_h_f;
        if (w_div_h <= resize_scale) {
          left =
              align_center_
                  ? std::round((rows * in_w_f - cols * in_h_f) / (2 * in_h_f))
                  : 0;
          scale_w =
              align_center_ ? (cols + 2 * left) : (rows * in_w_f) / in_h_f;
          scale_h = rows;
        } else {
          top = align_center_
                    ? std::round((cols * in_h_f - rows * in_w_f) / (2 * in_w_f))
                    : 0;
          scale_w = cols;
          scale_h = align_center_ ? (rows + 2 * top) : (cols * in_h_f) / in_w_f;
        }
        box.xmin *= scale_w / (in_w_ * 1.0);
        box.xmax *= scale_w / (in_w_ * 1.0);
        box.ymin *= scale_h / (in_h_ * 1.0);
        box.ymax *= scale_h / (in_h_ * 1.0);
        box.xmin -= left;
        box.xmax -= left;
        box.ymin -= top;
        box.ymax -= top;
      } else {
        box.xmin *= im_src.width / (in_w_ * 1.0);
        box.xmax *= im_src.width / (in_w_ * 1.0);
        box.ymin *= im_src.height / (in_h_ * 1.0);
        box.ymax *= im_src.height / (in_h_ * 1.0);
      }
    }
  }
}

REGISTER_DETECT_METHOD(fcos, DetectFcos);

}  // namespace Algorithm
