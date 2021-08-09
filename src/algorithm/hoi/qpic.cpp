//
// Created by yankai on 2021/5/11.
//

#include "qpic.hpp"

namespace Algorithm {

HOIQPIC::HOIQPIC(const tron::MetaNetParam& meta_net_param,
                 const Argument& argument)
    : IHoiMethod(argument) {
  net_.LoadXModel(meta_net_param.network(0), GetArgumentHelper(argument));

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  if (net_.has_argument("out_blob")) {
    out_str_ = net_.get_repeated_argument<std::string>("out_blob");
  } else {
    out_str_ = net_.out_blob();
  }
  CHECK_GE(out_str_.size(), 1);

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];

  in_num_ = in_c_ * in_h_ * in_w_;

  threshold_ = net_.get_single_argument<float>("threshold", 0.1);
  rel_correct_ = {{{0}, {2}}, {{0}, {1}}, {{0}, {1}}, {{0}, {4}}, {{0}, {3}}};
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", false);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", false);
  top_k_num_ = net_.get_single_argument<int>("top_k_num", 16);
  action_num_ = net_.get_single_argument<int>("action_num", 3);

  padding_value_ = net_.get_repeated_argument<float>("padding_value");
  if (padding_value_.empty()) {
    padding_value_ = {0, 0, 0};
  }

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));

  if (argument.GetSingleArgument<bool>("device_input", false)) {
    device_data_ = AllocateData(max_batch_size_ * in_num_ * sizeof(float));
  }
}

void HOIQPIC::Predict(const std::vector<cv::Mat>& im_mats,
                      std::vector<VecRelF>* Grels) {
  in_data_.resize(im_mats.size() * in_num_);
  for (int n = 0; n < im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          ocv_pipeline_->Run({&im_mat}, {&im_dst});
          RunOpenCVConvert({&im_dst}, {data});
        },
        im_mats[n], in_data_.data() + n * in_num_);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    Process({{in_str_, in_data_.data() + count * in_num_}},
            {{in_str_, in_shape_}}, Grels);
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendBoxes(im_mats, Grels);
}

void HOIQPIC::Predict(const std::vector<cv::Mat>& im_mats,
                      const std::vector<void*>& im_data,
                      std::vector<VecRelF>* Grels) {
  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    for (int b = 0; b < batch; ++b) {
      CHECK_NOTNULL(device_data_);
      context_->allocator()->copy(
          in_num_ * sizeof(float), im_data[count++],
          static_cast<float*>(device_data_.get()) + b * in_num_);
    }
    context_->synchronize();
    in_shape_[0] = batch;
    Process({{in_str_, device_data_.get()}}, {{in_str_, in_shape_}}, Grels);
  }

  AmendBoxes(im_mats, Grels);
}

inline void map_top_k(float* map_data, int data_size,
                      std::vector<VecFloat>& top_k_v, int top_k, int width,
                      int height, float threshold) {
  for (int k = 0; k < top_k; k++) {
    float max_obj = -1;
    int index = -1;
    for (int i = 0; i < data_size; i++) {
      if (map_data[i] > max_obj) {
        index = i;
        max_obj = map_data[i];
      }
    }
    map_data[index] = 0;
    if (max_obj < threshold)
      break;
    else {
      float x = index % width;
      float y = std::floor((index % (width * height)) / width);
      float cls = std::floor(index / (width * height));
      top_k_v.push_back({x, y, cls, max_obj});
    }
  }
}

inline void HOIQPIC::DecodeQPIC(std::vector<const float*> out_datas,
                                const std::vector<VecInt>& out_shapes,
                                VecRelF& rels) {
  CHECK_EQ(out_shapes[0][1], out_shapes[1][1]);
  CHECK_EQ(out_shapes[1][1], out_shapes[2][1]);
  CHECK_EQ(out_shapes[2][1], out_shapes[3][1]);

  int query_num = out_shapes[0][1];
  int obj_cls_num = out_shapes[0][2] - 1;
  int verb_cls_num = out_shapes[1][2] - 1;

  for (int i = 0; i < query_num; i++) {
    int obj_cls = -1;
    float obj_score = -1;
    for (int j = 0; j < obj_cls_num; j++) {
      if (out_datas[0][i * out_shapes[0][2] + j] > obj_score) {
        obj_score = out_datas[0][i * out_shapes[0][2] + j];
        obj_cls = j;
      }
    }

    int verb_cls = -1;
    float verb_score = -1;
    for (int j = 0; j < verb_cls_num; j++) {
      if (out_datas[1][i * out_shapes[1][2] + j] > verb_score) {
        verb_score = out_datas[1][i * out_shapes[1][2] + j];
        verb_cls = j;
      }
    }
    std::vector<VecInt> rel_ship_vec = rel_correct_[verb_cls];
    if (verb_score * obj_score < threshold_ ||
        std::find(rel_ship_vec[1].begin(), rel_ship_vec[1].end(), obj_cls) ==
            rel_ship_vec[1].end())
      continue;
    RelF rel;
    float box_sub_c_x = out_datas[2][i * out_shapes[2][2]];
    float box_sub_c_y = out_datas[2][i * out_shapes[2][2] + 1];
    float box_sub_c_w = out_datas[2][i * out_shapes[2][2] + 2];
    float box_sub_c_h = out_datas[2][i * out_shapes[2][2] + 3];

    rel.box_sub.label = 0;
    rel.box_sub.score = 1;
    rel.box_sub.xmin = (box_sub_c_x - box_sub_c_w / 2) * in_w_;
    rel.box_sub.ymin = (box_sub_c_y - box_sub_c_h / 2) * in_h_;
    rel.box_sub.xmax = (box_sub_c_x + box_sub_c_w / 2) * in_w_;
    rel.box_sub.ymax = (box_sub_c_y + box_sub_c_h / 2) * in_h_;

    float box_obj_c_x = out_datas[3][i * out_shapes[3][2]];
    float box_obj_c_y = out_datas[3][i * out_shapes[3][2] + 1];
    float box_obj_c_w = out_datas[3][i * out_shapes[3][2] + 2];
    float box_obj_c_h = out_datas[3][i * out_shapes[3][2] + 3];

    rel.box_obj.label = obj_cls;
    rel.box_obj.score = obj_score;
    rel.box_obj.xmin = (box_obj_c_x - box_obj_c_w / 2) * in_w_;
    rel.box_obj.ymin = (box_obj_c_y - box_obj_c_h / 2) * in_h_;
    rel.box_obj.xmax = (box_obj_c_x + box_obj_c_w / 2) * in_w_;
    rel.box_obj.ymax = (box_obj_c_y + box_obj_c_h / 2) * in_h_;
    rel.label = verb_cls;
    rel.score = verb_score * obj_score;
    rels.push_back(rel);
  }
  std::sort(rels.begin(), rels.end(),
            [](RelF x, RelF y) { return x.score > y.score; });
  rels = VecRelF(rels.begin(), rels.size() >= action_num_
                                   ? rels.begin() + action_num_
                                   : rels.end());
}

void HOIQPIC::Process(const std::map<std::string, void*>& data_map,
                      const std::map<std::string, VecInt>& shape_map,
                      std::vector<VecRelF>* Grels) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  std::vector<const float*> out_data;
  VecInt out_c;
  std::vector<VecInt> out_shapes;
  for (const auto& out_str : out_str_) {
    out_data.push_back(net_.GetBlobDataByName<float>(out_str));
    const auto& shape = net_.GetBlobShapeByName<float>(out_str);
    CHECK_GE(shape.size(), 2);
    CHECK_EQ(shape[0], in_shape_[0]);
    out_c.push_back(std::accumulate(shape.begin() + 1, shape.end(), 1,
                                    std::multiplies<int>()));
    out_shapes.push_back(shape);
  }

  for (int b = 0; b < in_shape_[0]; ++b) {
    std::vector<const float*> out_datas;
    VecRelF rels;
    for (int n = 0; n < out_str_.size(); ++n) {
      out_datas.push_back(out_data[n]);
      out_data[n] += out_c[n];
    }
    DecodeQPIC(out_datas, out_shapes, rels);
    Grels->push_back(std::move(rels));
  }
}

void HOIQPIC::AmendBoxes(const std::vector<cv::Mat>& im_mats,
                         std::vector<VecRelF>* Grels) const {
  CHECK_EQ(im_mats.size(), Grels->size());

  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    for (auto& rel : Grels->at(n)) {
      if (keep_ratio_) {
        float left = 0, top = 0, scale_w = 0, scale_h = 0,
              in_w_f = static_cast<float>(in_w_),
              in_h_f = static_cast<float>(in_h_);
        auto cols = static_cast<float>(im_mat.cols),
             rows = static_cast<float>(im_mat.rows);
        float w_div_h = cols / rows;
        float resize_scale = in_w_f / in_h_f;
        if (w_div_h <= resize_scale) {
          left = std::round((rows * in_w_f - cols * in_h_f) / (2 * in_h_f));
          scale_w = cols + 2 * left;
          scale_h = rows;
        } else {
          top = std::round((cols * in_h_f - rows * in_w_f) / (2 * in_w_f));
          scale_w = cols;
          scale_h = rows + 2 * top;
        }
        rel.box_obj.xmin *= scale_w / (in_w_ * 1.0);
        rel.box_obj.xmax *= scale_w / (in_w_ * 1.0);
        rel.box_obj.ymin *= scale_h / (in_h_ * 1.0);
        rel.box_obj.ymax *= scale_h / (in_h_ * 1.0);
        rel.box_obj.xmin -= left;
        rel.box_obj.xmax -= left;
        rel.box_obj.ymin -= top;
        rel.box_obj.ymax -= top;

        rel.box_sub.xmin *= scale_w / (in_w_ * 1.0);
        rel.box_sub.xmax *= scale_w / (in_w_ * 1.0);
        rel.box_sub.ymin *= scale_h / (in_h_ * 1.0);
        rel.box_sub.ymax *= scale_h / (in_h_ * 1.0);
        rel.box_sub.xmin -= left;
        rel.box_sub.xmax -= left;
        rel.box_sub.ymin -= top;
        rel.box_sub.ymax -= top;
      } else {
        rel.box_obj.xmin *= im_mat.cols / (in_w_ * 1.0);
        rel.box_obj.xmax *= im_mat.cols / (in_w_ * 1.0);
        rel.box_obj.ymin *= im_mat.rows / (in_h_ * 1.0);
        rel.box_obj.ymax *= im_mat.rows / (in_h_ * 1.0);

        rel.box_sub.xmin *= im_mat.cols / (in_w_ * 1.0);
        rel.box_sub.xmax *= im_mat.cols / (in_w_ * 1.0);
        rel.box_sub.ymin *= im_mat.rows / (in_h_ * 1.0);
        rel.box_sub.ymax *= im_mat.rows / (in_h_ * 1.0);
      }
    }
  }
}

REGISTER_HOI_METHOD(qpic, HOIQPIC);

}  // namespace Algorithm
