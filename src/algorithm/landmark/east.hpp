#ifndef SRC_ALGORITHM_LANDMARK_EAST_HPP
#define SRC_ALGORITHM_LANDMARK_EAST_HPP

#include "module.hpp"

namespace Algorithm {

class LandmarkEAST final : public ILandmarkMethod {
 public:
  LandmarkEAST(const tron::MetaNetParam &meta_net_param,
               const Shadow::ArgumentHelper &arguments);

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<VecPolygonF> *Gpolygons) override;

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<VecPolygonF> *Gpolygons);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_LANDMARK_EAST_HPP
