#include "ssd.hpp"

namespace Algorithm {

DetectSSD::DetectSSD(const tron::MetaNetParam& meta_net_param,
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
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  num_classes_ = net_.get_single_argument<int>("num_classes", 80);
  threshold_ = net_.get_single_argument<float>("threshold", 0.6);
  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  background_label_id_ =
      net_.get_single_argument<int>("background_label_id", 0);
  const auto& selected_labels =
      net_.get_repeated_argument<int>("selected_labels");
  selected_labels_.insert(selected_labels.begin(), selected_labels.end());
  output_max_score_ = net_.get_single_argument<bool>("output_max_score", true);
  output_normalized_box_ =
      net_.get_single_argument<bool>("output_normalized_box", true);
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
  SetSMCVPipeLine(CreatePipeLine("SMCVResizePipeLine", pipeline_argument));

  if (argument.GetSingleArgument<bool>("device_input", false)) {
    device_data_ = AllocateData(max_batch_size_ * in_num_ * sizeof(float));
  }
}

void DetectSSD::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectSSD::Predict(const std::vector<cv::Mat>& im_mats,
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

void DetectSSD::Predict(const std::vector<sm_image>& im_srcs,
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

void DetectSSD::Process(const std::map<std::string, void*>& data_map,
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
        if (label == background_label_id_) continue;
        if (!selected_labels_.empty() && !selected_labels_.count(label))
          continue;
        float score = out_data[1];
        if (score > threshold_) {
          BoxF box{};
          box.label = label;
          box.score = score;
          box.xmin = out_data[2];
          box.ymin = out_data[3];
          box.xmax = out_data[4];
          box.ymax = out_data[5];
          boxes.push_back(box);
        }
      } else {
        for (int c = 0; c < num_classes_; ++c) {
          if (c == background_label_id_) continue;
          if (!selected_labels_.empty() && !selected_labels_.count(c)) continue;
          float score = out_data[4 + c];
          if (score > threshold_) {
            BoxF box{};
            box.label = c;
            box.score = score;
            box.xmin = out_data[0];
            box.ymin = out_data[1];
            box.xmax = out_data[2];
            box.ymax = out_data[3];
            boxes.push_back(box);
          }
        }
      }
    }
    Gboxes->push_back(Helper::NMS(boxes, nms_threshold_));
  }
}

void DetectSSD::AmendBoxes(const std::vector<cv::Mat>& im_mats,
                           std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_mats.size(), Gboxes->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    for (auto& box : Gboxes->at(n)) {
      box.xmin *= im_mat.cols;
      box.xmax *= im_mat.cols;
      box.ymin *= im_mat.rows;
      box.ymax *= im_mat.rows;
    }
  }

  if (!output_normalized_box_) {
    for (int n = 0; n < im_mats.size(); ++n) {
      for (auto& box : Gboxes->at(n)) {
        box.xmin /= in_w_;
        box.xmax /= in_w_;
        box.ymin /= in_h_;
        box.ymax /= in_h_;
      }
    }
  }
}

void DetectSSD::AmendBoxes(const std::vector<sm_image>& im_srcs,
                           std::vector<VecBoxF>* Gboxes) const {
  CHECK_EQ(im_srcs.size(), Gboxes->size());

  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    for (auto& box : Gboxes->at(n)) {
      box.xmin *= im_src.width;
      box.xmax *= im_src.width;
      box.ymin *= im_src.height;
      box.ymax *= im_src.height;
    }
  }

  if (!output_normalized_box_) {
    for (int n = 0; n < im_srcs.size(); ++n) {
      for (auto& box : Gboxes->at(n)) {
        box.xmin /= in_w_;
        box.xmax /= in_w_;
        box.ymin /= in_h_;
        box.ymax /= in_h_;
      }
    }
  }
}

REGISTER_DETECT_METHOD(ssd, DetectSSD);
REGISTER_DETECT_METHOD(refinedet, DetectSSD);
REGISTER_DETECT_METHOD(sparsercnn, DetectSSD);

}  // namespace Algorithm
