#ifndef SRC_ALGORITHM_OCR_CRNN_HPP
#define SRC_ALGORITHM_OCR_CRNN_HPP

#include "base_method.hpp"

namespace Algorithm {

class OCRCRNN final : public OCRMethod {
 public:
  OCRCRNN() = default;

  void Setup(const tron::MetaNetParam &meta_net_param,
             const Shadow::ArgumentHelper &arguments) override;

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<OCRObject> *objects) override;

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<OCRObject> *objects);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  std::vector<std::string> keys_;
  int max_batch_size_, in_num_, in_c_, in_h_, in_w_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_CRNN_HPP
