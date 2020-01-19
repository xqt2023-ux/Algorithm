#include <fstream>

#include "classifyImpl.hpp"

#include "common/helper.hpp"
#include "common/log.hpp"

#define MAX_BATCH_SIZE 10

namespace Algorithm {
namespace Classify{

void ClassifyImpl::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  net_.Setup(gpu_id);

  bool disable_fp16 = std::ifstream("disable_fp16").is_open();
  net_.LoadModel(meta_net_param.network(0));

  const auto &in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  const auto &out_blob = net_.out_blob();
  CHECK_EQ(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;
  in_data_.resize(in_num_, 0);
}


void ClassifyImpl::Predict(const cv::Mat &im_mats,std::vector<float> &types) {

    Helper::ConvertData(
                im_mats, in_data_.data(),
                RectF(0, 0, im_mats.cols, im_mats.rows),
                in_c_, in_h_, in_w_);
    std::vector<std::vector<float>> temp;
    Process(in_data_,in_shape_,temp);
    types.push_back(temp[0][0]);
}

void ClassifyImpl::Predict(const cv::Mat &im_mats,const std::vector<cv::Rect> &rois,std::vector<std::vector<float>> &types){
    
    int batch=rois.size();
    for (int b = 0; b < batch; ++b) {
        Helper::ConvertData(
                im_mats, in_data_.data() + b * in_num_,
                RectF(rois[b]),
                in_c_, in_h_, in_w_);
    }
    Process(in_data_,in_shape_,types);
}

void ClassifyImpl::Process(const std::vector<float> &in_data, const std::vector<int> &in_shape,
                        std::vector<std::vector<float>> &types) {
    std::map<std::string, float *> data_map;
    std::map<std::string, std::vector<int>> shape_map;
    data_map[in_str_] = const_cast<float *>(in_data.data());
    shape_map[in_str_] = in_shape;

    net_.Forward(data_map, shape_map);

    const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
    const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);

    int batch = out_shape[0], out_c = out_shape[1];
    
    for (int b=0;b<batch;b++,out_data+=out_c){
        types.push_back({});
        for(auto iter=out_data;iter<out_data+out_c;iter++){
            types.back().push_back(*iter);
        }
    }
}
} // namespace Classify
}  // namespace Algorithm
