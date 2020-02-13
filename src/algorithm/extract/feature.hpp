#ifndef SRC_ALGORITHM_EXTRACT_FEATURE_HPP
#define SRC_ALGORITHM_EXTRACT_FEATURE_HPP

#include "base_method.hpp"

namespace Algorithm {

class ExtractFeature final : public ExtractMethod {
 public:
  ExtractFeature() = default;

  void Setup(const tron::MetaNetParam &meta_net_param,
             const Shadow::ArgumentHelper &arguments) override;

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<std::map<std::string, VecFloat>> *Gvalues) override;

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<std::map<std::string, VecFloat>> *Gvalues);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  int max_batch_size_, in_num_, in_c_, in_h_, in_w_;
  bool is_bgr_, do_normalize_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_FEATURE_HPP
