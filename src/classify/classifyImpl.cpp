#include <fstream>

#include "classifyImpl.hpp"

#include "common/helper.hpp"
#include "common/log.hpp"

#define MAX_BATCH_SIZE 10


namespace Algorithm {

namespace OCR {

void ClassifyImpl::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  net_.Setup(gpu_id);

  bool disable_fp16 = std::ifstream("disable_fp16").is_open();
  Shadow::ArgumentHelper arguments;
  arguments.AddSingleArgument<std::string>("backend_type", "TensorRT");
  arguments.AddSingleArgument<bool>("use_fp16", !disable_fp16);
  arguments.AddSingleArgument<int>("max_batch_size", MAX_BATCH_SIZE);
//  net_.LoadXModel(meta_net_param.network(2), arguments);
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

void ClassifyImpl::Predict(const std::vector<cv::Mat> &im_mats, VecInt *types) {
  types->clear();

  if (im_mats.empty()) return;

  int num_boxes = static_cast<int>(im_mats.size());

  VecInt batch_sizes;
  int num_batch = num_boxes / MAX_BATCH_SIZE;
  for (int n = 0; n < num_batch; ++n) {
    batch_sizes.push_back(MAX_BATCH_SIZE);
  }
  int left = num_boxes % MAX_BATCH_SIZE;
  if (left != 0) {
    batch_sizes.push_back(left);
  }

  int offset = 0;
  for (auto batch : batch_sizes) {
    in_shape_[0] = batch;
    in_data_.resize(batch * in_num_);
    for (int b = 0; b < batch; ++b) {
      Helper::ConvertData(
          im_mats[b + offset], in_data_.data() + b * in_num_,
          RectF(0, 0, im_mats[b + offset].cols, im_mats[b + offset].rows),
          in_c_, in_h_, in_w_);
    }

    Process(in_data_, in_shape_, types);

    offset += batch;
  }
}

void ClassifyImpl::Process(const VecFloat &in_data, const VecInt &in_shape,
                       VecInt *types) {
  std::map<std::string, float *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], out_c = out_shape[1];

  for (int b = 0; b < batch; ++b, out_data += out_c) {
    const float *max_score = std::max_element(out_data, out_data + out_c);
    types->push_back(max_score - out_data);
  }
}

    void ClassifyImpl::Predict(const std::vector<cv::Mat> &im_mats,std::vector<std::vector<float>> &types) {

        if (im_mats.empty()) return;

        int num_boxes = static_cast<int>(im_mats.size());

        VecInt batch_sizes;
        int num_batch = num_boxes / MAX_BATCH_SIZE;
        for (int n = 0; n < num_batch; ++n) {
            batch_sizes.push_back(MAX_BATCH_SIZE);
        }
        int left = num_boxes % MAX_BATCH_SIZE;
        if (left != 0) {
            batch_sizes.push_back(left);
        }

        int offset = 0;
        for (auto batch : batch_sizes) {
            in_shape_[0] = batch;
            in_data_.resize(batch * in_num_);
            for (int b = 0; b < batch; ++b) {
                Helper::ConvertData(
                        im_mats[b + offset], in_data_.data() + b * in_num_,
                        RectF(0, 0, im_mats[b + offset].cols, im_mats[b + offset].rows),
                        in_c_, in_h_, in_w_);
            }

            Process(in_data_, in_shape_, types);

            offset += batch;
        }
    }

    void ClassifyImpl::Process(const VecFloat &in_data, const VecInt &in_shape,
                            std::vector<std::vector<float>> &types) {
        std::map<std::string, float *> data_map;
        std::map<std::string, VecInt> shape_map;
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


}  // namespace OCR

}  // namespace TAD
