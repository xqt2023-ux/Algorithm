#include "yolo.hpp"

#include "common/log.hpp"
#include "common/util.hpp"

namespace Algorithm {

void DetectYOLO::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  net_.Setup(gpu_id);

  Shadow::ArgumentHelper arguments;
  arguments.AddSingleArgument<std::string>("backend_type", "Native");

  net_.LoadXModel(meta_net_param.network(0), arguments);

  const auto &in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  out_str_ = net_.out_blob();

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  max_batch_size_ =
      net_.get_single_argument<int>("max_batch_size", MAX_BATCH_SIZE);
  threshold_ = net_.get_single_argument<float>("threshold", 0.6);
  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
  num_classes_ = net_.get_single_argument<int>("num_classes", 80);
  version_ = net_.get_single_argument<int>("version", 3);
  num_km_ = net_.get_single_argument<int>("num_km", 3);
  biases_ = net_.get_repeated_argument<float>("biases");

  CHECK_EQ(out_str_.size(), biases_.size() / num_km_ / 2);
}

void DetectYOLO::Predict(const std::vector<cv::Mat> &im_mats,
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
                          cv::Rect2f(0, 0, 1, 1), in_c_, in_h_, in_w_, 0);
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

void DetectYOLO::Process(const VecFloat &in_data, const VecInt &in_shape,
                         std::vector<VecBoxF> *Gboxes) {
  std::map<std::string, void *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  Gboxes->clear();
  for (int b = 0; b < in_shape[0]; ++b) {
    VecBoxF all_boxes;
    for (int n = 0; n < out_str_.size(); ++n) {
      const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_[n]);
      const auto *out_data = net_.GetBlobDataByName<float>(out_str_[n]);

      int out_num = 1;
      for (int d = 1; d < out_shape.size(); ++d) {
        out_num *= out_shape[d];
      }

      VecBoxF boxes;
      ConvertDetections(const_cast<float *>(out_data) + b * out_num,
                        &biases_[n * num_km_ * 2], out_shape[1], out_shape[2],
                        &boxes);
      all_boxes.insert(all_boxes.begin(), boxes.begin(), boxes.end());
    }
    Gboxes->push_back(Helper::NMS(all_boxes, nms_threshold_));
  }
}

inline float activate(float x) { return 1.f / (1 + std::exp(-x)); }

inline void softmax(float *scores, int n) {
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

inline void ActivateSoftmax(int version, float *data, int classes, int num_km,
                            int out_h, int out_w) {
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

inline void ConvertBoxes(int version, const float *data, const float *biases,
                         int classes, int num_km, int in_h, int in_w, int out_h,
                         int out_w, float threshold, VecBoxF *boxes) {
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
    if (max_score > threshold) {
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

void DetectYOLO::ConvertDetections(float *data, const float *biases, int out_h,
                                   int out_w, VecBoxF *boxes) {
  ActivateSoftmax(version_, data, num_classes_, num_km_, out_h, out_w);
  ConvertBoxes(version_, data, biases, num_classes_, num_km_, in_h_, in_w_,
               out_h, out_w, threshold_, boxes);
}

}  // namespace Algorithm
