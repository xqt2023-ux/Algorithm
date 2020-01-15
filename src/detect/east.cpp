#include <fstream>

#include "east.hpp"

#include "lanms.hpp"

#include "common/helper.hpp"
#include "common/log.hpp"

#define MAX_BATCH_SIZE 1

namespace Algorithm {

namespace Detect {

#define MUTILFACTOR 10000.0

void polys2floats(const std::vector<lanms::Polygon> &polys,
                  std::vector<float> &boxes) {
  boxes.clear();
  for (size_t i = 0; i < polys.size(); i++) {
    auto &p = polys[i];
    auto &poly = p.poly;
    boxes.push_back(float(poly[0].X) / MUTILFACTOR);
    boxes.push_back(float(poly[0].Y) / MUTILFACTOR);
    boxes.push_back(float(poly[1].X) / MUTILFACTOR);
    boxes.push_back(float(poly[1].Y) / MUTILFACTOR);
    boxes.push_back(float(poly[2].X) / MUTILFACTOR);
    boxes.push_back(float(poly[2].Y) / MUTILFACTOR);
    boxes.push_back(float(poly[3].X) / MUTILFACTOR);
    boxes.push_back(float(poly[3].Y) / MUTILFACTOR);
    boxes.push_back(p.score);
  }
}

void postProcessingEAST(const float *data, std::vector<float> &boxes, int width,
                        int height) {
  float score_map_thresh = 0.2;
  float box_thresh = 0.1;
  float nms_thres = 0.2;
  const float *pData = data;
  int output_step = 5;
  int OUTPUT_HEIGHT = width;
  int OUTPUT_WIDTH = height;
  float scale_output = 4;
  float p[10];
  float rotate_matrix_x[2];
  float rotate_matrix_y[2];
  boxes.clear();
  std::vector<float> boxes_temp;
  int num_box = 0;
  cv::Mat score_map(OUTPUT_HEIGHT, OUTPUT_WIDTH, CV_32F);
  float *pScore = (float *)score_map.data;

  std::vector<float> boxes_temp_neg;

  for (int i = 0; i < OUTPUT_HEIGHT; i++)
    for (int j = 0; j < OUTPUT_WIDTH; j++) {
      float box_score = *pData++;
      *pScore++ = box_score;
      if (box_score < score_map_thresh) {
        pData += output_step;
      } else {
        float d0 = *pData++;
        float d1 = *pData++;
        float d2 = *pData++;
        float d3 = *pData++;
        float angle = *pData++;
        if (angle > 0) {
          p[0] = 0;
          p[1] = -d0 - d2;
          p[2] = d1 + d3;
          p[3] = p[1];
          p[4] = p[2];
          p[5] = 0;
          p[6] = 0;
          p[7] = 0;
          p[8] = d3;
          p[9] = -d2;

          rotate_matrix_x[0] = cos(angle);
          rotate_matrix_x[1] = sin(angle);

          rotate_matrix_y[0] = -sin(angle);
          rotate_matrix_y[1] = cos(angle);

        } else {
          p[0] = -d1 - d3;
          p[1] = -d0 - d2;
          p[2] = 0;
          p[3] = p[1];
          p[4] = 0;
          p[5] = 0;
          p[6] = p[0];
          p[7] = 0;
          p[8] = -d1;
          p[9] = -d2;

          rotate_matrix_x[0] = cos(-angle);
          rotate_matrix_x[1] = -sin(-angle);

          rotate_matrix_y[0] = sin(-angle);
          rotate_matrix_y[1] = cos(-angle);
        }

        float temp_rx[5];
        temp_rx[0] = p[0] * rotate_matrix_x[0] + p[1] * rotate_matrix_x[1];
        temp_rx[1] = p[2] * rotate_matrix_x[0] + p[3] * rotate_matrix_x[1];
        temp_rx[2] = p[4] * rotate_matrix_x[0] + p[5] * rotate_matrix_x[1];
        temp_rx[3] = p[6] * rotate_matrix_x[0] + p[7] * rotate_matrix_x[1];
        temp_rx[4] = p[8] * rotate_matrix_x[0] + p[9] * rotate_matrix_x[1];

        float temp_ry[5];
        temp_ry[0] = p[0] * rotate_matrix_y[0] + p[1] * rotate_matrix_y[1];
        temp_ry[1] = p[2] * rotate_matrix_y[0] + p[3] * rotate_matrix_y[1];
        temp_ry[2] = p[4] * rotate_matrix_y[0] + p[5] * rotate_matrix_y[1];
        temp_ry[3] = p[6] * rotate_matrix_y[0] + p[7] * rotate_matrix_y[1];
        temp_ry[4] = p[8] * rotate_matrix_y[0] + p[9] * rotate_matrix_y[1];

        float p3_in_origin_x = j * scale_output - temp_rx[4];
        float p3_in_origin_y = i * scale_output - temp_ry[4];

        boxes_temp.push_back((temp_rx[0] + p3_in_origin_x) * MUTILFACTOR);
        boxes_temp.push_back((temp_ry[0] + p3_in_origin_y) * MUTILFACTOR);
        boxes_temp.push_back((temp_rx[1] + p3_in_origin_x) * MUTILFACTOR);
        boxes_temp.push_back((temp_ry[1] + p3_in_origin_y) * MUTILFACTOR);
        boxes_temp.push_back((temp_rx[2] + p3_in_origin_x) * MUTILFACTOR);
        boxes_temp.push_back((temp_ry[2] + p3_in_origin_y) * MUTILFACTOR);
        boxes_temp.push_back((temp_rx[3] + p3_in_origin_x) * MUTILFACTOR);
        boxes_temp.push_back((temp_ry[3] + p3_in_origin_y) * MUTILFACTOR);
        boxes_temp.push_back(box_score);

        num_box++;
      }
    }

  int box_elt_num = 9;

  std::vector<lanms::Polygon> polys =
      lanms::merge_quadrangle_n9(&boxes_temp[0], num_box, nms_thres);
  polys2floats(polys, boxes_temp);

  // remove by mean

  for (int i = 0; i < boxes_temp.size() / box_elt_num; i++) {
    cv::Mat mask(OUTPUT_HEIGHT, OUTPUT_WIDTH, CV_8U, cv::Scalar(0));
    cv::Point root_points[1][4];
    root_points[0][0] = cv::Point(boxes_temp[i * box_elt_num] / 4,
                                  boxes_temp[i * box_elt_num + 1] / 4);
    root_points[0][1] = cv::Point(boxes_temp[i * box_elt_num + 2] / 4,
                                  boxes_temp[i * box_elt_num + 3] / 4);
    root_points[0][2] = cv::Point(boxes_temp[i * box_elt_num + 4] / 4,
                                  boxes_temp[i * box_elt_num + 5] / 4);
    root_points[0][3] = cv::Point(boxes_temp[i * box_elt_num + 6] / 4,
                                  boxes_temp[i * box_elt_num + 7] / 4);

    const cv::Point *ppt = {root_points[0]};
    int npt[] = {4};
    cv::fillPoly(mask, &ppt, npt, 1, cv::Scalar(255));
    cv::Scalar mean = cv::mean(score_map, mask);
    if (mean[0] > box_thresh) {
      for (int j = 0; j < box_elt_num - 1; j++) {
        boxes.push_back(boxes_temp[i * box_elt_num + j]);
      }
      boxes.push_back(mean[0]);
    }
  }
}

void EAST::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  net_.Setup(gpu_id);

  bool disable_fp16 = std::ifstream("disable_fp16").is_open();
  Shadow::ArgumentHelper arguments;
  arguments.AddSingleArgument<std::string>("backend_type", "TensorRT");
  arguments.AddSingleArgument<bool>("use_fp16", !disable_fp16);
  arguments.AddSingleArgument<int>("max_batch_size", MAX_BATCH_SIZE);
//  net_.LoadXModel(meta_net_param.network(0), arguments);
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
}


void EAST::Predict(const cv::Mat &im_mat, std::vector<Object> &pos) {

    in_data_.resize( in_num_);
    RectF rois(0,0,im_mat.size().width-1,im_mat.size().height-1);
    Helper::ConvertData(im_mat, in_data_.data(),
            rois, in_c_, in_h_,
                        in_w_, 0);
    std::vector<std::vector<Quad>> quads;
    Process(in_data_, in_shape_, 0, quads);
    pos.push_back(Object(quads[0][0]));
}


void EAST::Process(const std::vector<float> &in_data, const std::vector<int> &in_shape, int offset,std::vector<std::vector<Quad>> &quad) {
  std::map<std::string, float *> data_map;
  std::map<std::string, std::vector<int>> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);
  int out_offset = out_shape[1] * out_shape[2] * out_shape[3];
  for (int b = 0; b < in_shape[0]; ++b) {
    std::vector<float> buffer;
    quad.push_back({});
    postProcessingEAST(out_data + b * out_offset, buffer, out_shape[1],
                       out_shape[2]);
    for (int n = 0; n < buffer.size() / 9; ++n) {
      quad.back().push_back({});
      const float *buffer_data = buffer.data() + n * 9;
      for (int k = 0; k < 4; ++k, buffer_data += 2) {
        float x = buffer_data[0] ;
        float y = buffer_data[1] ;
        quad.back().back().p[k]=cv::Point2f(x,y);
      }
    }
  }
}

void EAST::Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::vector<Object>> &pos) {
    for(const auto & im:im_mats){
        pos.push_back({});
        Predict(im,pos.back());
    }
}

        void EAST::Predict(const cv::Mat &img, std::vector<cv::Rect> &rois, std::vector<std::vector<Object>> &pos) {
            for(auto roi:rois){
                auto im=img(roi);
                pos.push_back({});
                Predict(im,pos.back());
            }
        }

    }  // namespace Detect

}  // namespace Algorithm
