#include "crnn.hpp"

#include "common/log.hpp"

namespace Algorithm {

void OCRCRNN::Setup(const tron::MetaNetParam &meta_net_param,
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

  keys_ = net_.get_repeated_argument<std::string>("keys");
}

void OCRCRNN::Predict(const std::vector<cv::Mat> &im_mats,
                      std::vector<OCRObject> *objects) {
  objects->clear();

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
      const auto &im_mat = im_mats[count++];
      cv::Mat im_gray;
      cv::cvtColor(im_mat, im_gray, cv::COLOR_BGR2GRAY);
      cv::equalizeHist(im_gray, im_gray);
      Helper::ConvertData(im_gray, in_data_.data() + b * in_num_,
                          cv::Rect2f(0, 0, 1, 1), in_c_, in_h_, in_w_);
    }

    Process(in_data_, in_shape_, objects);
  }
}

void OCRCRNN::Process(const VecFloat &in_data, const VecInt &in_shape,
                      std::vector<OCRObject> *objects) {
  std::map<std::string, void *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], out_c = out_shape[1], num_classes = out_shape[2];

  for (int b = 0; b < batch; ++b) {
    VecInt seq(out_c);
    VecFloat seq_score(out_c);
    for (int c = 0; c < out_c; ++c, out_data += num_classes) {
      const float *max_score =
          std::max_element(out_data, out_data + num_classes);
      seq[c] = max_score - out_data;
      seq_score[c] = *max_score;
    }

    OCRObject object{};
    for (int c = 0; c < out_c; ++c) {
      if (seq[c] != 0 && !(c > 0 and seq[c] == seq[c - 1])) {
        object.content.append(keys_[seq[c] - 1]);
        object.scores.push_back(seq_score[c]);
      }
    }

    objects->push_back(object);
  }
}

}  // namespace Algorithm
