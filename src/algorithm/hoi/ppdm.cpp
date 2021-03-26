//
// Created by yankai on 2021/1/21.
//

#include "ppdm.hpp"

namespace Algorithm {

HOIPPDM::HOIPPDM(const tron::MetaNetParam& meta_net_param,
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

  threshold_ = net_.get_single_argument<float>("threshold", 0.01);
  rel_correct_ = {{{0}, {2}}, {{0}, {1}}, {{0}, {1}}, {{0}, {4}}, {{0}, {3}}};
  is_bgr_ = net_.get_single_argument<bool>("is_bgr", true);
  keep_ratio_ = net_.get_single_argument<bool>("keep_ratio", true);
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

  SetOpenCVPipeLine(CreatePipeLine("OpenCVYOLOV3PipeLine", pipeline_argument));

  if (argument.GetSingleArgument<bool>("device_input", false)) {
    device_data_ =
        allocator_->malloc(max_batch_size_ * in_num_ * sizeof(float), nullptr);
  }
}

void HOIPPDM::Predict(const std::vector<cv::Mat>& im_mats,
                      std::vector<VecRelF>* Grels) {
  Grels->clear();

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

void HOIPPDM::Predict(const std::vector<cv::Mat>& im_mats,
                      const std::vector<void*>& im_data,
                      std::vector<VecRelF>* Grels) {
  Grels->clear();

  CHECK_EQ(im_mats.size(), im_data.size());

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    for (int b = 0; b < batch; ++b) {
      CHECK_NOTNULL(device_data_);
      allocator_->copy(in_num_ * sizeof(float), im_data[count++],
                       static_cast<float*>(device_data_) + b * in_num_);
    }
    allocator_->synchronize();

    in_shape_[0] = batch;

    Process({{in_str_, device_data_}}, {{in_str_, in_shape_}}, Grels);
  }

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

inline void HOIPPDM::DecodePPDM(std::vector<const float*> out_datas,
                                const std::vector<VecInt>& out_shapes,
                                VecRelF& rels) {
  int hm_size = out_shapes[0][1] * out_shapes[0][2] * out_shapes[0][3];
  VecFloat hm_nms(hm_size, 0);
  for (int i = 0; i < hm_size; i++) {
    hm_nms[i] = out_datas[0][i] == out_datas[1][i] ? out_datas[0][i] : 0;
  }
  int rel_size = out_shapes[3][1] * out_shapes[3][2] * out_shapes[3][3];
  VecFloat rel_nms(rel_size, 0);
  for (int i = 0; i < hm_size; i++) {
    rel_nms[i] = out_datas[3][i] == out_datas[4][i] ? out_datas[3][i] : 0;
  }
  int width = out_shapes[0][2];
  int height = out_shapes[0][3];
  int map_size = width * height;

  std::vector<VecFloat> sub_top_k;
  std::vector<VecFloat> obj_top_k;
  std::vector<VecFloat> rel_top_k;
  float threshold_update = threshold_;

  map_top_k(hm_nms.data(), map_size, sub_top_k, top_k_num_, width, height,
            threshold_update);
  threshold_update /= sub_top_k.empty() ? 1 : sub_top_k[0][3];
  map_top_k(hm_nms.data(), hm_size, obj_top_k, top_k_num_, width, height,
            threshold_update);
  threshold_update /= obj_top_k.empty() ? 1 : obj_top_k[0][3];
  map_top_k(rel_nms.data(), rel_size, rel_top_k, top_k_num_, width, height,
            threshold_update);
  std::vector<VecInt> rel_tri_vec = {};
  for (auto& rel : rel_top_k) {
    int rel_pt = static_cast<int>(map_size * rel[2] + width * rel[1] + rel[0]);
    float sub_offset_x = out_datas[5][rel_pt];
    float sub_offset_y = out_datas[5][rel_pt + map_size];
    float obj_offset_x = out_datas[6][rel_pt];
    float obj_offset_y = out_datas[6][rel_pt + map_size];
    float max_dis_obj = -1;
    int index_obj = -1;

    float max_dis_sub = -1;
    int index_sub = -1;

    for (int i = 0; i < sub_top_k.size(); i++) {
      auto rel_ship_vec = rel_correct_[rel[2]];
      VecInt sub_list = rel_ship_vec[0];
      if (std::find(sub_list.begin(), sub_list.end(),
                    static_cast<int>(sub_top_k[i][2])) == sub_list.end())
        continue;

      float dis_sub_x_score =
          1 / (std::abs(rel[0] - sub_offset_x - sub_top_k[i][0]) + 1);
      float dis_sub_y_score =
          1 / (std::abs(rel[1] - sub_offset_y - sub_top_k[i][1]) + 1);

      float dis_sub_score = dis_sub_x_score * dis_sub_y_score * sub_top_k[i][3];
      if (max_dis_sub < dis_sub_score) {
        max_dis_sub = dis_sub_score;
        index_sub = i;
      }
    }

    for (int i = 0; i < obj_top_k.size(); i++) {
      auto rel_ship_vec = rel_correct_[rel[2]];
      VecInt obj_list = rel_ship_vec[1];
      if (std::find(obj_list.begin(), obj_list.end(),
                    static_cast<int>(obj_top_k[i][2])) == obj_list.end())
        continue;

      float dis_obj_x_score =
          1 / (std::abs(rel[0] - obj_offset_x - obj_top_k[i][0]) + 1);
      float dis_obj_y_score =
          1 / (std::abs(rel[1] - obj_offset_y - obj_top_k[i][1]) + 1);

      float dis_obj_score = dis_obj_x_score * dis_obj_y_score * obj_top_k[i][3];
      if (max_dis_obj < dis_obj_score) {
        max_dis_obj = dis_obj_score;
        index_obj = i;
      }
    }
    if (index_sub == -1 || index_obj == -1) continue;
    VecInt rel_tri = {static_cast<int>(rel[2]), index_sub, index_obj};

    if (std::find(rel_tri_vec.begin(), rel_tri_vec.end(), rel_tri) ==
        rel_tri_vec.end()) {
      rel_tri_vec.push_back(rel_tri);
    } else {
      continue;
    }

    auto& sub = sub_top_k[index_sub];
    auto& obj = obj_top_k[index_obj];

    float hoi_score = rel[3] * sub[3] * obj[3];
    if (hoi_score < threshold_) continue;

    float sub_x = sub[0];
    float sub_y = sub[1];
    float obj_x = obj[0];
    float obj_y = obj[1];

    if (out_datas.size() == 8) {
      sub_x += out_datas[7][static_cast<int>(sub[0] + sub[1] * width)];
      sub_y +=
          out_datas[7][static_cast<int>(sub[0] + sub[1] * width) + map_size];

      obj_x += out_datas[7][static_cast<int>(obj[0] + obj[1] * width)];
      obj_y +=
          out_datas[7][static_cast<int>(obj[0] + obj[1] * width) + map_size];
    }

    float sub_x_min =
        sub_x - out_datas[2][static_cast<int>(sub[0] + sub[1] * width)] / 2;
    float sub_x_max =
        sub_x + out_datas[2][static_cast<int>(sub[0] + sub[1] * width)] / 2;
    float sub_y_min =
        sub_y -
        out_datas[2][static_cast<int>(sub[0] + sub[1] * width) + map_size] / 2;
    float sub_y_max =
        sub_y +
        out_datas[2][static_cast<int>(sub[0] + sub[1] * width) + map_size] / 2;

    float obj_x_min =
        obj_x - out_datas[2][static_cast<int>(obj[0] + obj[1] * width)] / 2;
    float obj_x_max =
        obj_x + out_datas[2][static_cast<int>(obj[0] + obj[1] * width)] / 2;
    float obj_y_min =
        obj_y -
        out_datas[2][static_cast<int>(obj[0] + obj[1] * width) + map_size] / 2;
    float obj_y_max =
        obj_y +
        out_datas[2][static_cast<int>(obj[0] + obj[1] * width) + map_size] / 2;

    RelF relf;

    int w_scale = (in_shape_[2] / width);
    int h_scale = (in_shape_[3] / height);

    relf.box_obj.xmin = obj_x_min * w_scale;
    relf.box_obj.xmax = obj_x_max * w_scale;
    relf.box_obj.ymin = obj_y_min * h_scale;
    relf.box_obj.ymax = obj_y_max * h_scale;
    relf.box_obj.label = static_cast<int>(obj[2]);
    relf.box_obj.score = obj[3];

    relf.box_sub.xmin = sub_x_min * w_scale;
    relf.box_sub.xmax = sub_x_max * w_scale;
    relf.box_sub.ymin = sub_y_min * h_scale;
    relf.box_sub.ymax = sub_y_max * h_scale;
    relf.box_sub.label = static_cast<int>(sub[2]);
    relf.box_sub.score = sub[3];

    relf.label = static_cast<int>(rel[2]);
    relf.score = hoi_score;
    rels.push_back(relf);
  }
  std::sort(rels.begin(), rels.end(),
            [](RelF x, RelF y) { return x.score > y.score; });
  rels = VecRelF(rels.begin(), rels.size() >= action_num_
                                   ? rels.begin() + action_num_
                                   : rels.end());
}

void HOIPPDM::Process(const std::map<std::string, void*>& data_map,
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
    DecodePPDM(out_datas, out_shapes, rels);
    Grels->push_back(std::move(rels));
  }
}

REGISTER_HOI_METHOD(ppdm, HOIPPDM);

}  // namespace Algorithm
