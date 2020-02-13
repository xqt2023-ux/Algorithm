#include "ssd.hpp"

#include "common/log.hpp"

namespace Algorithm {

void DetectSSD::Setup(const tron::MetaNetParam &meta_net_param,
                      const Shadow::ArgumentHelper &arguments) {
  net_.Setup(arguments.GetSingleArgument<int>("gpu_id", 0));

  net_.LoadXModel(meta_net_param.network(0), arguments);

  const auto &in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  const auto &out_blob = net_.out_blob();
  CHECK_EQ(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  max_batch_size_ =
      arguments.GetSingleArgument<int>("max_batch_size", MAX_BATCH_SIZE);

  threshold_ = net_.get_single_argument<float>("threshold", 0.6);
  background_label_id_ = 0;
  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  const auto &selected_labels =
      net_.get_repeated_argument<int>("selected_labels", VecInt{});
  for (auto label : selected_labels) {
    selected_labels_.insert(label);
  }
}

void DetectSSD::Predict(const std::vector<cv::Mat> &im_mats,
                        std::vector<VecBoxF> *Gboxes) {
  Gboxes->clear();

  VecInt batch_sizes(im_mats.size() / max_batch_size_, max_batch_size_);
  auto left = im_mats.size() % max_batch_size_;
  if (left != 0) {
    batch_sizes.push_back(left);
  }

  int count = 0;
  for (auto batch : batch_sizes) {
    in_shape_[0] = batch;
    in_data_.resize(batch * in_num_);
    for (int b = 0; b < batch; ++b) {
      Helper::ConvertData(im_mats[count++], in_data_.data() + b * in_num_,
                          cv::Rect2f(0, 0, 1, 1), in_c_, in_h_, in_w_);
    }

    Process(in_data_, in_shape_, Gboxes);
  }

  CHECK_EQ(im_mats.size(), Gboxes->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto &im_mat = im_mats[n];
    for (auto &box : Gboxes->at(n)) {
      box.xmin *= im_mat.cols;
      box.xmax *= im_mat.cols;
      box.ymin *= im_mat.rows;
      box.ymax *= im_mat.rows;
    }
  }
}

void DetectSSD::Process(const VecFloat &in_data, const VecInt &in_shape,
                        std::vector<VecBoxF> *Gboxes) {
  std::map<std::string, void *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], num_priors = out_shape[1], num_data = out_shape[2];

  for (int b = 0; b < batch; ++b) {
    VecBoxF boxes;
    for (int n = 0; n < num_priors; ++n, out_data += num_data) {
      int label = static_cast<int>(out_data[0]);
      if (label == background_label_id_) continue;
      if (!selected_labels_.empty() && !selected_labels_.count(label)) continue;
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
    }
    Gboxes->push_back(Helper::NMS(boxes, nms_threshold_));
  }
}

}  // namespace Algorithm
