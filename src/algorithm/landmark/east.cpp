#include "east.hpp"

#include "lanms.hpp"

namespace Algorithm {

LandmarkEAST::LandmarkEAST(const tron::MetaNetParam& meta_net_param,
                           const Argument& argument)
    : ILandmarkMethod(argument) {
  net_.LoadXModel(ParamToBuffer(meta_net_param.network(0)),
                  GetArgument(argument));

  const auto& inputs = net_.Inputs();
  CHECK_EQ(inputs.size(), 1);
  in_str_ = inputs[0];

  const auto& outputs = net_.Outputs();
  CHECK_GE(outputs.size(), 1);
  out_str_ = outputs[0];

  in_type_ = net_.GetBlobTypeByName(in_str_);
  in_shape_ = net_.GetBlobShapeByName(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  num_data_ = in_c_ * in_h_ * in_w_ * GetElementSize(in_type_);

  argument_ = Argument(net_.GetArgument());

  heatmap_peak_threshold_ =
      argument_.GetRepeatedArgument<float>("heatmap_peak_thresh", {});
  use_keypoint_ = argument_.GetSingleArgument<bool>("use_keypoint", false);
  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", false);
  keep_ratio_ = argument_.GetSingleArgument<bool>("keep_ratio", true);
  box_threshold_ = argument_.GetSingleArgument<float>("box_threshold", 0.2f);
  mean_threshold_ = argument_.GetSingleArgument<float>("mean_threshold", 0.1f);
  align_center_ = argument_.GetSingleArgument<bool>("align_center", false);

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddSingleArgument<bool>("align_center", align_center_);
  pipeline_argument.AddSingleArgument<bool>("to_float", in_type_ == "float");
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  pipeline_argument.AddSingleArgument<std::string>("pipeline_info",
                                                   pipeline_info_);
  SetSMCVPipeLine(CreatePipeLine(pipeline_type_, pipeline_argument));
#endif
}

void LandmarkEAST::Predict(const std::vector<cv::Mat>& im_mats,
                           std::vector<VecPolygonF>* Gpolygons) {
  auto in_data = AllocateData<std::uint8_t>(im_mats.size() * num_data_);

  VecSizeI im_sizes;
  for (int n = 0; n < im_mats.size(); ++n) {
    const auto& im_mat = im_mats[n];
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          ocv_pipeline_->Run({&im_mat}, {data});
        },
        im_mat, in_data.get() + n * num_data_);
    im_sizes.emplace_back(im_mat.cols, im_mat.rows);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<VecPolygonF> Bpolygons;
    Process({{in_str_, in_data.get() + count * num_data_}},
            {{in_str_, in_shape_}}, &Bpolygons);
    Gpolygons->insert(Gpolygons->end(), Bpolygons.begin(), Bpolygons.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendPolygons(im_sizes, Gpolygons);
}

#if defined(USE_SMCV)
void LandmarkEAST::Predict(const std::vector<sm_image>& im_srcs,
                           std::vector<VecPolygonF>* Gpolygons) {
  int num_data =
      num_data_ / (im_srcs.empty() ? 1 : get_data_length_div(im_srcs.back()));

  auto in_data = AllocateData<std::uint8_t>(im_srcs.size() * num_data);

  VecSizeI im_sizes;
  for (int n = 0; n < im_srcs.size(); ++n) {
    const auto& im_src = im_srcs[n];
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          smcv_pipeline_->Run({&im_src, context_.get()}, {data});
        },
        im_src, in_data.get() + n * num_data);
    im_sizes.emplace_back(im_src.width, im_src.height);
  }

  int count = 0;
  while (count < im_srcs.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<VecPolygonF> Bpolygons;
    Process({{in_str_, in_data.get() + count * num_data}},
            {{in_str_, in_shape_}}, &Bpolygons);
    Gpolygons->insert(Gpolygons->end(), Bpolygons.begin(), Bpolygons.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());

  AmendPolygons(im_sizes, Gpolygons);
}
#endif

namespace {

#define MUTILFACTOR 10000.0f

void polys2floats(const std::vector<lanms::Polygon>& polys,
                  std::vector<float>& boxes) {
  boxes.clear();
  for (const auto& p : polys) {
    const auto& poly = p.poly;
    boxes.push_back(static_cast<float>(poly[0].X) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[0].Y) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[1].X) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[1].Y) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[2].X) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[2].Y) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[3].X) / MUTILFACTOR);
    boxes.push_back(static_cast<float>(poly[3].Y) / MUTILFACTOR);
    boxes.push_back(p.score / p.count);
  }
}

void east_post_process(const float* data, int out_h, int out_w,
                       float box_threshold, float mean_threshold,
                       VecPolygonF* polygons) {
  polygons->clear();

  cv::Mat score_map(out_h, out_w, CV_32F);
  auto* score_ptr = reinterpret_cast<float*>(score_map.data);

  std::vector<float> boxes;
  for (int h = 0; h < out_h; ++h) {
    for (int w = 0; w < out_w; ++w) {
      float box_score = *data++;
      *score_ptr++ = box_score;
      if (box_score < box_threshold) {
        data += 5;
      } else {
        float p[10], rotate_matrix_x[2], rotate_matrix_y[2];

        float d0 = *data++;
        float d1 = *data++;
        float d2 = *data++;
        float d3 = *data++;
        float angle = *data++;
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
          rotate_matrix_x[0] = std::cos(angle);
          rotate_matrix_x[1] = std::sin(angle);
          rotate_matrix_y[0] = -std::sin(angle);
          rotate_matrix_y[1] = std::cos(angle);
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
          rotate_matrix_x[0] = std::cos(-angle);
          rotate_matrix_x[1] = -std::sin(-angle);
          rotate_matrix_y[0] = std::sin(-angle);
          rotate_matrix_y[1] = std::cos(-angle);
        }

        float temp_rx[5], temp_ry[5];
        temp_rx[0] = p[0] * rotate_matrix_x[0] + p[1] * rotate_matrix_x[1];
        temp_rx[1] = p[2] * rotate_matrix_x[0] + p[3] * rotate_matrix_x[1];
        temp_rx[2] = p[4] * rotate_matrix_x[0] + p[5] * rotate_matrix_x[1];
        temp_rx[3] = p[6] * rotate_matrix_x[0] + p[7] * rotate_matrix_x[1];
        temp_rx[4] = p[8] * rotate_matrix_x[0] + p[9] * rotate_matrix_x[1];
        temp_ry[0] = p[0] * rotate_matrix_y[0] + p[1] * rotate_matrix_y[1];
        temp_ry[1] = p[2] * rotate_matrix_y[0] + p[3] * rotate_matrix_y[1];
        temp_ry[2] = p[4] * rotate_matrix_y[0] + p[5] * rotate_matrix_y[1];
        temp_ry[3] = p[6] * rotate_matrix_y[0] + p[7] * rotate_matrix_y[1];
        temp_ry[4] = p[8] * rotate_matrix_y[0] + p[9] * rotate_matrix_y[1];

        float p3_in_origin_x = w * 4 - temp_rx[4];
        float p3_in_origin_y = h * 4 - temp_ry[4];

        boxes.push_back((temp_rx[0] + p3_in_origin_x) * MUTILFACTOR);
        boxes.push_back((temp_ry[0] + p3_in_origin_y) * MUTILFACTOR);
        boxes.push_back((temp_rx[1] + p3_in_origin_x) * MUTILFACTOR);
        boxes.push_back((temp_ry[1] + p3_in_origin_y) * MUTILFACTOR);
        boxes.push_back((temp_rx[2] + p3_in_origin_x) * MUTILFACTOR);
        boxes.push_back((temp_ry[2] + p3_in_origin_y) * MUTILFACTOR);
        boxes.push_back((temp_rx[3] + p3_in_origin_x) * MUTILFACTOR);
        boxes.push_back((temp_ry[3] + p3_in_origin_y) * MUTILFACTOR);
        boxes.push_back(box_score);
      }
    }
  }

  const auto& polys =
      lanms::merge_quadrangle_n9(boxes.data(), boxes.size() / 9, 0.2f);

  polys2floats(polys, boxes);

  const auto* boxes_ptr = boxes.data();
  for (int n = 0; n < boxes.size() / 9; ++n, boxes_ptr += 9) {
    std::vector<std::vector<cv::Point>> points(1);
    for (int k = 0; k < 4; ++k) {
      points[0].emplace_back(boxes_ptr[2 * k] / 4, boxes_ptr[2 * k + 1] / 4);
    }
    cv::Mat mask(out_h, out_w, CV_8U, cv::Scalar(0));
    cv::fillPoly(mask, points, cv::Scalar(255));

    const auto& mean = cv::mean(score_map, mask);

    if (mean[0] > mean_threshold) {
      PolygonF polygon{};
      for (int k = 0; k < 4; ++k) {
        polygon.points.emplace_back(boxes_ptr[2 * k], boxes_ptr[2 * k + 1]);
      }
      polygon.score = boxes_ptr[8];
      polygon.label = 1;
      polygons->push_back(std::move(polygon));
    }
  }
}

void keypoint_post_process(const float* data, int out_c, int out_h, int out_w,
                           std::vector<float> heatmap_peak_thresh,
                           VecPolygonF* polygons) {
  polygons->clear();
  VecPolygonF peaks;
  for (int n = 0; n < out_c; n++) {
    cv::Mat heatmap(out_h, out_w, CV_32FC1,
                    (unsigned char*)(data + n * out_h * out_w));
    cv::GaussianBlur(heatmap, heatmap, cv::Size(15, 15), 2.5, 2.5);

    for (int y = 1; y < out_h - 1; y++) {
      float* value = heatmap.ptr<float>(y) + 1;
      float* value_top = heatmap.ptr<float>(y - 1) + 1;
      float* value_bottom = heatmap.ptr<float>(y + 1) + 1;
      for (int x = 1; x < out_w - 1;
           x++, value++, value_top++, value_bottom++) {
        if (*(value) > heatmap_peak_thresh[n] && *value > *(value - 1) &&
            *value > *(value + 1) && *value > *value_top &&
            *value > *value_bottom) {
          auto peak = PolygonF({PointF(x, y, *value)});
          peak.label = n;
          peaks.push_back(peak);
        }
      }
    }
  }
  for (auto peak : peaks) {
    bool flag = true;
    for (int n = 0; n < out_c; n++) {
      if (peak.points[0].score <
          *(data + n * out_h * out_w + int(peak.points[0].y) * out_w +
            int(peak.points[0].x))) {
        flag = false;
        break;
      }
    }
    if (flag) {
      polygons->push_back(peak);
    }
  }
}

}  // namespace

void LandmarkEAST::Process(const std::map<std::string, void*>& data_map,
                           const std::map<std::string, VecInt>& shape_map,
                           std::vector<VecPolygonF>* Bpolygons) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Run(ConvertDataMap(data_map), shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName(out_str_);

  int batch = out_shape[0],
      out_offset = out_shape[1] * out_shape[2] * out_shape[3];

  Bpolygons->resize(batch);

  auto func = [&](int b) {
    if (use_keypoint_) {
      keypoint_post_process(out_data + b * out_offset, out_shape[1],
                            out_shape[2], out_shape[3], heatmap_peak_threshold_,
                            &Bpolygons->at(b));
    } else {
      east_post_process(out_data + b * out_offset, out_shape[1], out_shape[2],
                        box_threshold_, mean_threshold_, &Bpolygons->at(b));
    }
  };

  parallel_->Run(0, batch, 1, func);
}

void LandmarkEAST::AmendPolygons(const VecSizeI& im_sizes,
                                 std::vector<VecPolygonF>* Gpolygons) const {
  CHECK_EQ(im_sizes.size(), Gpolygons->size());

  for (int n = 0; n < im_sizes.size(); ++n) {
    const auto& im_size = im_sizes[n];
    if (keep_ratio_) {
      float left = 0, top = 0, scale_w = 0, scale_h = 0,
            in_w_f = static_cast<float>(in_w_),
            in_h_f = static_cast<float>(in_h_);
      auto cols = static_cast<float>(im_size.w),
           rows = static_cast<float>(im_size.h);
      float w_div_h = cols / rows;
      float resize_scale = in_w_f / in_h_f;
      if (w_div_h <= resize_scale) {
        left = align_center_
                   ? std::round((rows * in_w_f - cols * in_h_f) / (2 * in_h_f))
                   : 0;
        scale_w = align_center_ ? (cols + 2 * left) : (rows * in_w_f) / in_h_f;
        scale_h = rows;
      } else {
        top = align_center_
                  ? std::round((cols * in_h_f - rows * in_w_f) / (2 * in_w_f))
                  : 0;
        scale_w = cols;
        scale_h = align_center_ ? (rows + 2 * top) : (cols * in_h_f) / in_w_f;
      }
      for (auto& polygon : Gpolygons->at(n)) {
        for (auto& point : polygon.points) {
          point.x *= scale_w / (in_w_ * 1.f);
          point.y *= scale_h / (in_h_ * 1.f);
          point.x -= left;
          point.y -= top;
        }
      }
    } else {
      float r_h = im_size.h / static_cast<float>(in_h_);
      float r_w = im_size.w / static_cast<float>(in_w_);
      for (auto& polygon : Gpolygons->at(n)) {
        for (auto& point : polygon.points) {
          point.x *= r_w;
          point.y *= r_h;
        }
      }
    }
  }
}

iexchange_sp LandmarkEAST::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Run(exchange->in_data_map, exchange->in_shape_map);

  const auto& shape = net_.GetBlobShapeByName(out_str_);
  auto count =
      std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
  auto data = net_.GetBlobDataByName<float>(out_str_);
  exchange->out_data_map.insert({out_str_, VecFloat(data, data + count)});
  exchange->out_shape_map.insert({out_str_, shape});

  return exchange;
}

iexchange_sp LandmarkEAST::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  const auto* out_data = exchange->out_data_map[out_str_].data();
  const auto& out_shape = exchange->out_shape_map[out_str_];

  CHECK_EQ(out_shape[0], exchange->batch_size);

  int out_offset = out_shape[1] * out_shape[2] * out_shape[3];

  auto callback_exchange =
      std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto landmark_exchange =
      std::make_shared<LandmarkExchange>(callback_exchange);

  landmark_exchange->results.resize(landmark_exchange->batch_size);

  auto func = [&](int b) {
    if (use_keypoint_) {
      keypoint_post_process(out_data + b * out_offset, out_shape[1],
                            out_shape[2], out_shape[3], heatmap_peak_threshold_,
                            &landmark_exchange->results[b]);
    } else {
      east_post_process(out_data + b * out_offset, out_shape[1], out_shape[2],
                        box_threshold_, mean_threshold_,
                        &landmark_exchange->results[b]);
    }
  };

  parallel_->Run(0, landmark_exchange->batch_size, 1, func);

  AmendPolygons(landmark_exchange->im_sizes, &landmark_exchange->results);

  return landmark_exchange;
}

REGISTER_LANDMARK_METHOD(east, LandmarkEAST);
REGISTER_LANDMARK_METHOD(keypoint, LandmarkEAST);

}  // namespace Algorithm
