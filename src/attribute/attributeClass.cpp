#include <fstream>

#include "attributeClass.hpp"
#include "common/log.hpp"
#include "common/util.hpp"
#include "document.h"
#include "common/type.hpp"

#define MAX_BATCH_SIZE 12
using namespace Algorithm;
using namespace Attribute;

static VecString task_names{"vehicle-feature", "prob-type", "prob-direction",
                            "prob-color", "prob-brand"};

// static VecFloat vehicle_features(1280,0);
static VecInt vehicle_type_info{0, 1, 2, 3, 4};
static VecInt vehicle_direction_info{0, 1, 2};
static VecInt vehicle_color_info{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
static VecInt vehicle_brand_info(405, 0);

// void AttributeClass::Setup(const tron::MetaNetParam &meta_net_param, int
// gpu_id) {
AttributeEngine::AttributeEngine(const tron::MetaNetParam &meta_net_param,
                                 int gpu_id, int num_attrs) {
  net_.Setup(gpu_id);

  bool disable_fp16 = std::ifstream("disable_fp16").is_open();
  Shadow::ArgumentHelper arguments;
  arguments.AddSingleArgument<std::string>("backend_type", "TensorRT");
  arguments.AddSingleArgument<int>("max_batch_size", MAX_BATCH_SIZE);
  arguments.AddSingleArgument<bool>("use_fp16", !disable_fp16);
  net_.LoadXModel(meta_net_param.network(0), arguments);
  //net_.LoadModel(meta_net_param.network(0));

  const auto &in_blob = net_.in_blob();

  in_str_ = in_blob[0];

  const auto &out_blob = net_.out_blob();

  // CHECK_EQ(out_blob.size(), 7);
  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  CHECK_EQ(out_blob.size(), num_attrs);
  if (num_attrs == 1) {
    out_str_ = out_blob[0];
    num_class_ = net_.get_single_argument<int>("num_classes", 1000);
  } else {
    for (int i = 0; i < num_attrs; ++i) {
      out_strs_.push_back(out_blob[i]);
    }
    num_classes_ =
          net_.get_repeated_argument<int>("num_classes", {1000, 1000});
    CHECK_EQ(out_blob.size(), num_classes_.size());
  }
}

AttributeEngine::~AttributeEngine() { LOG(INFO) << "Deconstruct DetectModule"; }

void AttributeEngine::Predict(
    Algorithm::VecMat &images, std::vector<VecRectF> &boxes,
    std::vector<std::vector<AttributeInfo>> &attributes, int batch_size) {
  Profiler profiler;
  attributes.clear();
  std::vector<AttributeInfo> temp_res;
  CHECK_EQ(images.size(), boxes.size());
  int total_rect_num = 0;
  profiler.tic("convert Data");
  for (int i = 0; i < boxes.size(); i++) {
    total_rect_num += boxes[i].size();
  }
  in_data_.resize(total_rect_num * in_num_, 0);
  int offset = 0;
  for (int i = 0; i < boxes.size(); i++) {
    for (int j = 0; j < boxes[i].size(); j++) {
      auto roi = boxes[i][j];
      ConvertData(*images[i], in_data_.data() + (in_num_ * offset), roi, in_c_,
                  in_h_, in_w_);
      offset++;
    }
  }
  //std::cout << offset << std::endl;
  profiler.toc("convert Data");
  int num_batch = total_rect_num / batch_size;
  if (total_rect_num % batch_size != 0) {
    num_batch++;
  }
  profiler.tic("Predict attr");
  for (int i = 0; i < num_batch; i++) {
    int start_idx = i * batch_size;
    int end_idx = (i + 1) * batch_size;
    if (end_idx > total_rect_num) {
      end_idx = total_rect_num - 1;
      batch_size_ = end_idx - start_idx + 1;
    } else {
      batch_size_ = batch_size;
    }
    std::vector<AttributeInfo> tmp_images_attr;
    ProcessBatch(in_data_.data() + (start_idx * in_num_), tmp_images_attr);
    temp_res.insert(temp_res.end(), tmp_images_attr.begin(),
                    tmp_images_attr.end());
  }
  profiler.toc("Predict attr");
  CHECK_EQ(temp_res.size(), total_rect_num);
  offset = 0;
  for (int i = 0; i < boxes.size(); i++) {
    std::vector<AttributeInfo> temp;
    for (int j = 0; j < boxes[i].size(); j++) {
      temp.push_back(temp_res[offset]);
      offset++;
    }
    attributes.push_back(temp);
  }
  LOG(INFO)<<profiler.get_stats_str();
  //std::cout << profiler.get_stats_str() << std::endl;
}

void AttributeEngine::Predict(
        Algorithm::VecMat &images, std::vector<VecRectF> &boxes,
    std::vector<std::vector<AttributeInfos>> &attributes, int batch_size) {
  Profiler profiler;
  attributes.clear();
  std::vector<AttributeInfos> temp_res;
  CHECK_EQ(images.size(), boxes.size());
  int total_rect_num = 0;
  profiler.tic("convert Data");
  for (int i = 0; i < boxes.size(); i++) {
    total_rect_num += boxes[i].size();
  }
  in_data_.resize(total_rect_num * in_num_, 0);
  int offset = 0;
  for (int i = 0; i < boxes.size(); i++) {
    for (int j = 0; j < boxes[i].size(); j++) {
      auto roi = boxes[i][j];
      ConvertData(*images[i], in_data_.data() + (in_num_ * offset), roi, in_c_,
                  in_h_, in_w_);
      offset++;
    }
  }
  profiler.toc("convert Data");
  int num_batch = total_rect_num / batch_size;
  if (total_rect_num % batch_size != 0) {
    num_batch++;
  }
  profiler.tic("Predict attr");
  for (int i = 0; i < num_batch; i++) {
    int start_idx = i * batch_size;
    int end_idx = (i + 1) * batch_size;
    if (end_idx > total_rect_num) {
      end_idx = total_rect_num - 1;
      batch_size_ = end_idx - start_idx + 1;
    } else {
      batch_size_ = batch_size;
    }
    std::vector<AttributeInfos> tmp_images_attr;
    ProcessBatch(in_data_.data() + (start_idx * in_num_), tmp_images_attr);
    temp_res.insert(temp_res.end(), tmp_images_attr.begin(),
                    tmp_images_attr.end());
  }
  profiler.toc("Predict attr");
  CHECK_EQ(temp_res.size(), total_rect_num);
  offset = 0;
  for (int i = 0; i < boxes.size(); i++) {
    std::vector<AttributeInfos> temp;
    for (int j = 0; j < boxes[i].size(); j++) {
      temp.push_back(temp_res[offset]);
      offset++;
    }
    attributes.push_back(temp);
  }
  //std::cout << profiler.get_stats_str() << std::endl;
}


void AttributeEngine::Process(
    const VecFloat &in_data, const VecInt &in_shape,
    std::vector<std::vector<std::pair<int, float>>> &Battributes,
    std::vector<std::vector<float>> &vehicle_feature) {
  std::map<std::string, float *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  ///*
  const auto *feature_data = net_.GetBlobDataByName<float>(task_names[0]);
  const auto *type_data = net_.GetBlobDataByName<float>(task_names[1]);
  const auto *direction_data = net_.GetBlobDataByName<float>(task_names[2]);
  const auto *color_data = net_.GetBlobDataByName<float>(task_names[3]);
  const auto *brand_data = net_.GetBlobDataByName<float>(task_names[4]);
  for (int b = 0; b < in_shape[0]; ++b) {
    std::vector<std::pair<int, float>> score_pair;
    std::vector<float> features;
    VecFloat model_vehicle_feature(feature_data,
                                   feature_data + num_classes_[0]);
    features.assign(model_vehicle_feature.begin(), model_vehicle_feature.end());
    feature_data += num_classes_[0];

    VecFloat type_scores(type_data, type_data + num_classes_[1]);
    int type_index = Util::top_k(type_scores, 1)[0];
    score_pair.emplace_back(vehicle_type_info[type_index],
                            type_scores[type_index]);
    type_data += num_classes_[1];

    VecFloat direction_scores(direction_data, direction_data + num_classes_[2]);
    int direction_index = Util::top_k(direction_scores, 1)[0];
    score_pair.emplace_back(vehicle_direction_info[direction_index],
                            direction_scores[direction_index]);
    direction_data += num_classes_[2];

    VecFloat color_scores(color_data, color_data + num_classes_[3]);
    int color_index = Util::top_k(color_scores, 1)[0];
    score_pair.emplace_back(vehicle_color_info[color_index],
                            color_scores[color_index]);
    color_data += num_classes_[3];
    // vehicle brand default
    VecFloat brand_scores(brand_data, brand_data + num_classes_[4]);
    int brand_index = Util::top_k(brand_scores, 1)[0];
    score_pair.emplace_back(vehicle_brand_info[brand_index],
                            brand_scores[brand_index]);
    brand_data += num_classes_[4];
    Battributes.push_back(score_pair);
    vehicle_feature.push_back(features);
  }
}

void AttributeEngine::ProcessBatch(
    float *in_data, vector<Attribute::AttributeInfo> &attributes) {
  Profiler profiler;
  std::map<std::string, float *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data);
  VecInt in_shape = VecInt{batch_size_, in_c_, in_w_, in_h_};
  shape_map[in_str_] = in_shape;
  net_.Forward(data_map, shape_map);
  //std::cout << profiler.get_stats_str() << std::endl;
  AttributeInfo temp_res;
  ///*
  const auto *type_data = net_.GetBlobDataByName<float>(out_str_);
  for (int b = 0; b < in_shape[0]; ++b) {
    std::vector<std::pair<int, float>> score_pair;
    VecFloat type_scores(type_data, type_data + num_class_);
    int type_index = Util::top_k(type_scores, 1)[0];
    score_pair.emplace_back(vehicle_type_info[type_index],
                            type_scores[type_index]);
    type_data += num_class_;
    temp_res.label = type_index;
    temp_res.score = type_scores[type_index];
    attributes.push_back(temp_res);
  }
}

void AttributeEngine::ProcessBatch(
    float *in_data, vector<Attribute::AttributeInfos> &attributes) {
  Profiler profiler;
  std::map<std::string, float *> data_map;
  std::map<std::string, VecInt> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data);
  VecInt in_shape = VecInt{batch_size_, in_c_, in_w_, in_h_};
  shape_map[in_str_] = in_shape;
  net_.Forward(data_map, shape_map);

  for (int b = 0; b < in_shape[0]; ++b) {
    AttributeInfos temp_reses;
    if (out_strs_.size() >= 1){
      for (int i = 0; i < out_strs_.size(); ++i) {
        const auto *type_data = net_.GetBlobDataByName<float>(out_strs_[i]);
        AttributeInfo temp_res;
        std::vector<std::pair<int, float>> score_pair;
        VecFloat type_scores(type_data + b * num_classes_[i],
                            type_data + b * num_classes_[i] + num_classes_[i]);
        int type_index = Util::top_k(type_scores, 1)[0];
        score_pair.emplace_back(vehicle_type_info[type_index],
                                type_scores[type_index]);
        temp_res.label = type_index;
        temp_res.score = type_scores[type_index];
        temp_reses.push_back(temp_res);
      }
    }
    else{
        const auto *type_data = net_.GetBlobDataByName<float>(out_str_);
        AttributeInfo temp_res;
        std::vector<std::pair<int, float>> score_pair;
        VecFloat type_scores(type_data + b * num_class_,
                            type_data + b * num_class_ + num_class_);
        int type_index = Util::top_k(type_scores, 1)[0];
        score_pair.emplace_back(vehicle_type_info[type_index],
                                type_scores[type_index]);
        temp_res.label = type_index;
        temp_res.score = type_scores[type_index];
        temp_reses.push_back(temp_res);

    }

    attributes.push_back(temp_reses);
  }
}

void AttributeEngine::ConvertData(const cv::Mat &im_mat, float *data,
                                  const RectF &roi, int channel, int height,
                                  int width) {
  int flag = 1;
  bool transpose = false;
  CHECK(!im_mat.empty());
  CHECK_NOTNULL(data);

  int c_ = im_mat.channels(), h_ = im_mat.rows, w_ = im_mat.cols;
  int dst_spatial_dim = height * width;

  if (roi.w <= 1 && roi.h <= 1) {
    if (roi.x < 0 || roi.y < 0 || roi.x + roi.w > 1 || roi.y + roi.h > 1) {
      LOG(FATAL) << "Crop region overflow!";
    }
  } else if (roi.w > 1 && roi.h > 1) {
    if (roi.x < 0 || roi.y < 0 || roi.x + roi.w > w_ || roi.y + roi.h > h_) {
      LOG(FATAL) << "Crop region overflow!";
    }
  } else {
    LOG(FATAL) << "Crop scale must be the same!";
  }

  float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr,
        *data_gray = nullptr;
  if (channel == 3 && flag == 0) {
    // Convert to RRRGGGBBB
    data_r = data;
    data_g = data + dst_spatial_dim;
    data_b = data + (dst_spatial_dim << 1);
  } else if (channel == 3 && flag == 1) {
    // Convert to BBBGGGRRR
    data_r = data + (dst_spatial_dim << 1);
    data_g = data + dst_spatial_dim;
    data_b = data;
  } else if (channel == 1) {
    // Convert to Gray
    data_gray = data;
  } else {
    LOG(FATAL) << "Unsupported flag " << flag;
  }

  auto roi_x = static_cast<int>(roi.w <= 1 ? roi.x * w_ : roi.x);
  auto roi_y = static_cast<int>(roi.h <= 1 ? roi.y * h_ : roi.y);
  auto roi_w = static_cast<int>(roi.w <= 1 ? roi.w * w_ : roi.w);
  auto roi_h = static_cast<int>(roi.h <= 1 ? roi.h * h_ : roi.h);

  cv::Rect cv_roi(roi_x, roi_y, roi_w, roi_h);
  cv::Size cv_size(width, height);

  cv::Mat im_resize;
  if (roi_x != 0 || roi_y != 0 || roi_w != w_ || roi_h != h_) {
    cv::resize(im_mat(cv_roi), im_resize, cv_size);
  } else {
    cv::resize(im_mat, im_resize, cv_size);
  }

  int dst_h = height, dst_w = width;
  if (transpose) {
    cv::transpose(im_resize, im_resize);
    dst_h = width, dst_w = height;
  }

  if (channel == 3) {
    CHECK_EQ(c_, 3);
    for (int h = 0; h < dst_h; ++h) {
      const auto *data_src = im_resize.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_b++ = static_cast<float>(*data_src++);
        *data_g++ = static_cast<float>(*data_src++);
        *data_r++ = static_cast<float>(*data_src++);
      }
    }
  } else if (channel == 1) {
    cv::Mat im_gray;
    cv::cvtColor(im_resize, im_gray, cv::COLOR_BGR2GRAY);
    for (int h = 0; h < dst_h; ++h) {
      const auto *data_src = im_gray.ptr<uchar>(h);
      for (int w = 0; w < dst_w; ++w) {
        *data_gray++ = static_cast<float>(*data_src++);
      }
    }
  } else {
    LOG(FATAL) << "Unsupported flag " << flag;
  }
}

// inline void ConvertData(const cv::Mat &im_mat, float *data, const RectF &roi,
//                        int channel, int height, int width, int flag = 1,
//                        bool transpose = false) {
//
//}
#if 0
void Attribute::ConvertData(const cv::Mat &im_mat, float *data, const RectF &roi,
                        int channel, int height, int width, int flag = 1,
                        bool transpose = false) {
    CHECK(!im_mat.empty());
    CHECK_NOTNULL(data);

    int c_ = im_mat.channels(), h_ = im_mat.rows, w_ = im_mat.cols;
    int dst_spatial_dim = height * width;

    if (roi.w <= 1 && roi.h <= 1) {
        if (roi.x < 0 || roi.y < 0 || roi.x + roi.w > 1 || roi.y + roi.h > 1) {
            LOG(FATAL) << "Crop region overflow!";
        }
    } else if (roi.w > 1 && roi.h > 1) {
        if (roi.x < 0 || roi.y < 0 || roi.x + roi.w > w_ || roi.y + roi.h > h_) {
            LOG(FATAL) << "Crop region overflow!";
        }
    } else {
        LOG(FATAL) << "Crop scale must be the same!";
    }

    float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr,
            *data_gray = nullptr;
    if (channel == 3 && flag == 0) {
        // Convert to RRRGGGBBB
        data_r = data;
        data_g = data + dst_spatial_dim;
        data_b = data + (dst_spatial_dim << 1);
    } else if (channel == 3 && flag == 1) {
        // Convert to BBBGGGRRR
        data_r = data + (dst_spatial_dim << 1);
        data_g = data + dst_spatial_dim;
        data_b = data;
    } else if (channel == 1) {
        // Convert to Gray
        data_gray = data;
    } else {
        LOG(FATAL) << "Unsupported flag " << flag;
    }

    auto roi_x = static_cast<int>(roi.w <= 1 ? roi.x * w_ : roi.x);
    auto roi_y = static_cast<int>(roi.h <= 1 ? roi.y * h_ : roi.y);
    auto roi_w = static_cast<int>(roi.w <= 1 ? roi.w * w_ : roi.w);
    auto roi_h = static_cast<int>(roi.h <= 1 ? roi.h * h_ : roi.h);

    cv::Rect cv_roi(roi_x, roi_y, roi_w, roi_h);
    cv::Size cv_size(width, height);

    cv::Mat im_resize;
    if (roi_x != 0 || roi_y != 0 || roi_w != w_ || roi_h != h_) {
        cv::resize(im_mat(cv_roi), im_resize, cv_size);
    } else {
        cv::resize(im_mat, im_resize, cv_size);
    }

    int dst_h = height, dst_w = width;
    if (transpose) {
        cv::transpose(im_resize, im_resize);
        dst_h = width, dst_w = height;
    }

    if (channel == 3) {
        CHECK_EQ(c_, 3);
        for (int h = 0; h < dst_h; ++h) {
            const auto *data_src = im_resize.ptr<uchar>(h);
            for (int w = 0; w < dst_w; ++w) {
                *data_b++ = static_cast<float>(*data_src++);
                *data_g++ = static_cast<float>(*data_src++);
                *data_r++ = static_cast<float>(*data_src++);
            }
        }
    } else if (channel == 1) {
        cv::Mat im_gray;
        cv::cvtColor(im_resize, im_gray, cv::COLOR_BGR2GRAY);
        for (int h = 0; h < dst_h; ++h) {
            const auto *data_src = im_gray.ptr<uchar>(h);
            for (int w = 0; w < dst_w; ++w) {
                *data_gray++ = static_cast<float>(*data_src++);
            }
        }
    } else {
        LOG(FATAL) << "Unsupported flag " << flag;
    }
}

#endif

/*
void Attribute::Predict(const cv::Mat
&im_mat,std::vector<std::vector<std::pair<int, float>>> *Gattributes) {
//void Attribute::Predict(const cv::Mat &im_mat,std::vector<std::pair<int,
float>> *Gattributes) { Gattributes->clear();

int batch=1;
in_data_.resize(batch * in_num_, 0);
in_shape_[0] = batch;

Process(in_data_, in_shape_, Gattributes);


}


void Attribute::Process(
        const VecFloat &in_data, const VecInt &in_shape,
        std::vector<std::vector<std::pair<int, float>>> *Battributes) {
        std::map<std::string, float *> data_map;
        std::map<std::string, VecInt> shape_map;
        data_map[in_str_] = const_cast<float *>(in_data.data());
        shape_map[in_str_] = in_shape;

        net_.Forward(data_map, shape_map);

        //
        const auto *gender_data = net_.GetBlobDataByName<float>(task_names[0]);
        const auto *hat_data = net_.GetBlobDataByName<float>(task_names[1]);
        const auto *bag_data = net_.GetBlobDataByName<float>(task_names[2]);
        const auto *handbag_data = net_.GetBlobDataByName<float>(task_names[3]);
        const auto *backpack_data =
net_.GetBlobDataByName<float>(task_names[4]); const auto *updress_data =
net_.GetBlobDataByName<float>(task_names[5]); const auto *downdress_data =
net_.GetBlobDataByName<float>(task_names[6]);

        for (int b = 0; b < in_shape[0]; ++b) {
        std::vector<std::pair<int, float>> score_pair;

        VecFloat gender_scores(gender_data, gender_data + num_classes_[0]);
        int gender_index = Util::top_k(gender_scores, 1)[0];
        score_pair.emplace_back(gender_info[gender_index],
                gender_scores[gender_index]);
        gender_data += num_classes_[0];

        VecFloat hat_scores(hat_data, hat_data + num_classes_[1]);
        int hat_index = Util::top_k(hat_scores, 1)[0];
        score_pair.emplace_back(hat_info[hat_index], hat_scores[hat_index]);
        hat_data += num_classes_[1];

        VecFloat bag_scores(bag_data, bag_data + num_classes_[2]);
        int bag_index = Util::top_k(bag_scores, 1)[0];
        score_pair.emplace_back(bag_info[bag_index], bag_scores[bag_index]);
        bag_data += num_classes_[2];

        VecFloat handbag_scores(handbag_data, handbag_data + num_classes_[3]);
        int handbag_index = Util::top_k(handbag_scores, 1)[0];
        score_pair.emplace_back(handbag_info[handbag_index],
                handbag_scores[handbag_index]);
        handbag_data += num_classes_[3];

        VecFloat backpack_scores(backpack_data, backpack_data +
num_classes_[4]); int backpack_index = Util::top_k(backpack_scores, 1)[0];
        score_pair.emplace_back(backpack_info[backpack_index],
                backpack_scores[backpack_index]);
        backpack_data += num_classes_[4];

        VecFloat updress_scores(updress_data, updress_data + num_classes_[5]);
        int updress_index = Util::top_k(updress_scores, 1)[0];
        score_pair.emplace_back(updress_info[updress_index],
                updress_scores[updress_index]);
        updress_data += num_classes_[5];

        VecFloat downdress_scores(downdress_data, downdress_data +
num_classes_[6]); int downdress_index = Util::top_k(downdress_scores, 1)[0];
        score_pair.emplace_back(downdress_info[downdress_index],
                downdress_scores[downdress_index]);
        downdress_data += num_classes_[6];

        Battributes->push_back(score_pair);
        }


}



*/

//    }  // namespace vehicleAttribute
