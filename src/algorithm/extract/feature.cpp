#include "feature.hpp"

#include "common/log.hpp"

namespace Algorithm {

void ExtractFeature::Setup(const tron::MetaNetParam &meta_net_param,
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

  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);
  do_normalize_ = net_.get_single_argument<bool>("do_normalize", false);
}

void ExtractFeature::Predict(
    const std::vector<cv::Mat> &im_mats,
    std::vector<std::map<std::string, VecFloat>> *Gvalues) {
  Gvalues->clear();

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
      if (is_bgr_) {
        Helper::ConvertData(im_mat, in_data_.data() + b * in_num_,
                            cv::Rect2f(0, 0, 1, 1), in_c_, in_h_, in_w_, 1);
      } else {
        Helper::ConvertData(im_mat, in_data_.data() + b * in_num_,
                            cv::Rect2f(0, 0, 1, 1), in_c_, in_h_, in_w_, 0);
      }
    }

    Process(in_data_, in_shape_, Gvalues);
  }
}

void ExtractFeature::Process(
    const VecFloat &in_data, const VecInt &in_shape,
    std::vector<std::map<std::string, VecFloat>> *Gvalues) {
  std::map<std::string, void *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], out_c = out_shape[1];

  for (int b = 0; b < batch; ++b, out_data += out_c) {
    VecFloat feature(out_data, out_data + out_c);

    if (do_normalize_) {
      double sum_f = 0;
      for (auto f : feature) {
        sum_f += f * f;
      }
      double norm = std::sqrt(sum_f);
      for (auto &f : feature) {
        f /= norm;
      }
    }

    std::map<std::string, VecFloat> fea_map;
    fea_map["feature"] = feature;

    Gvalues->push_back(fea_map);
  }
}

}  // namespace Algorithm
