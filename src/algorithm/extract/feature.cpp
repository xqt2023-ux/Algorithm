#include "feature.hpp"

namespace Algorithm {

ExtractFeature::ExtractFeature(const tron::MetaNetParam &meta_net_param,
                               const Shadow::ArgumentHelper &arguments)
    : IExtractMethod(arguments) {
  net_.Setup(device_id_);

  net_.LoadXModel(meta_net_param.network(0), arguments);

  const auto &in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  if (net_.has_argument("out_blob")) {
    out_str_ = net_.get_repeated_argument<std::string>("out_blob");
  } else {
    out_str_ = net_.out_blob();
  }
  CHECK_GE(out_str_.size(), 1);

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);
  do_normalize_ = net_.get_single_argument<bool>("do_normalize", false);

  categories_ = arguments.GetRepeatedArgument<std::string>("categories");
  CHECK_EQ(out_str_.size(), categories_.size());
}

void ExtractFeature::Predict(
    const std::vector<cv::Mat> &im_mats,
    std::vector<std::map<std::string, VecFloat>> *Gvalues) {
  Gvalues->clear();

  const auto &batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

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

  std::vector<const float *> out_data;
  VecInt out_c;
  for (const auto &out_str : out_str_) {
    out_data.push_back(net_.GetBlobDataByName<float>(out_str));
    const auto &shape = net_.GetBlobShapeByName<float>(out_str);
    CHECK_GE(shape.size(), 2);
    CHECK_EQ(shape[0], in_shape[0]);
    out_c.push_back(std::accumulate(shape.begin() + 1, shape.end(), 1,
                                    std::multiplies<int>()));
  }

  for (int b = 0; b < in_shape[0]; ++b) {
    std::map<std::string, VecFloat> fea_map;
    for (int n = 0; n < out_str_.size(); ++n) {
      VecFloat feature(out_data[n], out_data[n] + out_c[n]);
      if (do_normalize_) {
        Helper::Normalize(feature);
      }
      fea_map.insert({categories_[n], feature});
      out_data[n] += out_c[n];
    }
    Gvalues->push_back(std::move(fea_map));
  }
}

REGISTER_EXTRACT_METHOD(feature, ExtractFeature);
REGISTER_EXTRACT_METHOD(classify, ExtractFeature);

}  // namespace Algorithm
