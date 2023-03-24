#include "dbnet.hpp"

#include "lanms.hpp"

namespace Algorithm {

LandmarkDBNET::LandmarkDBNET(const tron::MetaNetParam& meta_net_param,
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

  is_bgr_ = argument_.GetSingleArgument<bool>("is_bgr", true);
  keep_ratio_ = argument_.GetSingleArgument<bool>("keep_ratio", true);
  box_threshold_ = argument_.GetSingleArgument<float>("box_threshold", 0.5f);
  pixel_threshold_ =
      argument_.GetSingleArgument<float>("pixel_threshold", 0.3f);
  unclip_ratio_ = argument_.GetSingleArgument<float>("unclip_ratio", 1.8f);
  min_size_ = argument_.GetSingleArgument<int>("min_size", 3);
  align_center_ = argument_.GetSingleArgument<bool>("align_center", true);
  padding_value_ = argument_.GetRepeatedArgument<float>(
      "padding_value", {255.0f, 255.0f, 255.0f});

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  pipeline_argument.AddSingleArgument<bool>("is_bgr", is_bgr_);
  pipeline_argument.AddSingleArgument<bool>("keep_ratio", keep_ratio_);
  pipeline_argument.AddSingleArgument<bool>("align_center", align_center_);
  pipeline_argument.AddRepeatedArgument<float>("padding_value", padding_value_);
  pipeline_argument.AddSingleArgument<bool>("to_float", in_type_ == "float");
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  pipeline_argument.AddSingleArgument<std::string>("pipeline_info",
                                                   pipeline_info_);
  SetSMCVPipeLine(CreatePipeLine(pipeline_type_, pipeline_argument));
#endif
}

void LandmarkDBNET::Predict(const std::vector<cv::Mat>& im_mats,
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
void LandmarkDBNET::Predict(const std::vector<sm_image>& im_srcs,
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

void post_process(const float* data, int out_h, int out_w, int categories_num,
                  float box_threshold, float pixel_threshold,
                  float unclip_ratio, int min_size, VecPolygonF* polygons) {
  polygons->clear();
  for (int cate_id = 1; cate_id <= categories_num; cate_id++) {
    cv::Mat pred_map(out_h, out_w, CV_32FC1,
                     const_cast<void*>(static_cast<const void*>(
                         data + (cate_id - 1) * out_h * out_w)));
    cv::Mat bit_map;
    cv::threshold(pred_map, bit_map, pixel_threshold, 1, cv::THRESH_BINARY);
    bit_map.convertTo(bit_map, CV_8UC1, 255);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bit_map, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    int count = 0;
    for (auto& contour : contours) {
      if (count++ > 100) break;

      int x_min = INT_MAX, x_max = -INT_MAX, y_min = INT_MAX, y_max = -INT_MAX;

      for (auto& point : contour) {
        point.x = Util::constrain<int>(0, out_w - 1, point.x);
        point.y = Util::constrain<int>(0, out_h - 1, point.y);
        x_min = point.x < x_min ? point.x : x_min;
        x_max = point.x > x_max ? point.x : x_max;
        y_min = point.y < y_min ? point.y : y_min;
        y_max = point.y > y_max ? point.y : y_max;
      }

      std::vector<std::vector<cv::Point>> points_tmp(1);
      for (auto& point : contour) {
        points_tmp[0].emplace_back(point.x - x_min, point.y - y_min);
      }

      int rect_w = x_max - x_min + 1;
      int rect_h = y_max - y_min + 1;
      cv::Mat mask(rect_h, rect_w, CV_8U, cv::Scalar(0));

      cv::fillPoly(mask, points_tmp, cv::Scalar(1));
      const auto& score_mean_v =
          cv::mean(pred_map(cv::Rect(x_min, y_min, rect_w, rect_h)), mask);
      float score_mean = score_mean_v[0];
      if (score_mean < box_threshold) continue;

      auto minRect = cv::minAreaRect(contour);
      std::vector<cv::Point2f> boxPts(4);
      minRect.points(boxPts.data());
      int sside = minRect.size.width < minRect.size.height
                      ? minRect.size.width
                      : minRect.size.height;
      if (sside < min_size) continue;
      if (boxPts.size() != 4) continue;
      std::sort(boxPts.begin(), boxPts.end(),
                [](cv::Point2f& a, cv::Point2f& b) { return a.y < b.y; });

      if (boxPts[0].x > boxPts[1].x) {
        std::swap(boxPts[0], boxPts[1]);
      }
      if (boxPts[2].x < boxPts[3].x) {
        std::swap(boxPts[2], boxPts[3]);
      }

      lanms::cl::Clipper clip;
      lanms::cl::Path poly;
      for (auto& boxPt : boxPts) {
        poly.emplace_back(boxPt.x, boxPt.y);
      }
      lanms::cl::Paths expand_poly;
      double area = lanms::cl::Area(poly);
      double length = lanms::Length(poly);
      double distance = area * unclip_ratio / (length + 1e-10);
      lanms::cl::ClipperOffset offset;
      offset.AddPath(poly, lanms::cl::jtRound, lanms::cl::etClosedPolygon);
      offset.Execute(expand_poly, distance);
      std::vector<cv::Point2i> expand_box_point;
      if (expand_poly.empty()) continue;
      for (auto& e_poly_point : expand_poly[0]) {
        expand_box_point.emplace_back(e_poly_point.X, e_poly_point.Y);
      }

      auto minRect_expand = cv::minAreaRect(expand_box_point);
      std::vector<cv::Point2f> boxExpandPts(4);
      minRect_expand.points(boxExpandPts.data());
      if (boxExpandPts.size() != 4) continue;
      std::sort(boxExpandPts.begin(), boxExpandPts.end(),
                [](cv::Point2f& a, cv::Point2f& b) { return a.y < b.y; });

      if (boxExpandPts[0].x > boxExpandPts[1].x) {
        std::swap(boxExpandPts[0], boxExpandPts[1]);
      }
      if (boxExpandPts[2].x < boxExpandPts[3].x) {
        std::swap(boxExpandPts[2], boxExpandPts[3]);
      }
      int sside_expand = minRect_expand.size.width < minRect_expand.size.height
                             ? minRect_expand.size.width
                             : minRect_expand.size.height;
      if (sside_expand < min_size + 2) continue;
      Polygon<float> polygon;
      polygon.score = score_mean;
      polygon.label = cate_id;
      for (auto& box_point : boxExpandPts) {
        polygon.points.emplace_back(box_point.x, box_point.y);
      }
      polygons->push_back(std::move(polygon));
    }
  }
}

}  // namespace

void LandmarkDBNET::Process(const std::map<std::string, void*>& data_map,
                            const std::map<std::string, VecInt>& shape_map,
                            std::vector<VecPolygonF>* Bpolygons) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Run(ConvertDataMap(data_map), shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName(out_str_);

  int batch = out_shape[0];
  int out_offset, categories_num, mask_h, mask_w;
  int out_dim_size = out_shape.size();
  CHECK(out_dim_size == 3 || out_dim_size == 4);
  categories_num = out_dim_size == 3 ? 1 : out_shape[1];
  mask_h = out_shape[out_dim_size - 2];
  mask_w = out_shape[out_dim_size - 1];
  out_offset = categories_num * mask_h * mask_w;

  Bpolygons->resize(batch);

  auto func = [&](int b) {
    post_process(out_data + b * out_offset, mask_h, mask_w, categories_num,
                 box_threshold_, pixel_threshold_, unclip_ratio_, min_size_,
                 &Bpolygons->at(b));
  };

  parallel_->Run(0, batch, 1, func);
}

void LandmarkDBNET::AmendPolygons(const VecSizeI& im_sizes,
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

iexchange_sp LandmarkDBNET::ForwardProcess(const iexchange_sp& exchange) {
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

iexchange_sp LandmarkDBNET::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  const auto* out_data = exchange->out_data_map[out_str_].data();
  const auto& out_shape = exchange->out_shape_map[out_str_];

  CHECK_EQ(out_shape[0], exchange->batch_size);

  int out_offset, categories_num, mask_h, mask_w;
  int out_dim_size = out_shape.size();
  CHECK(out_dim_size == 3 || out_dim_size == 4);
  categories_num = out_dim_size == 3 ? 1 : out_shape[1];
  mask_h = out_shape[out_dim_size - 2];
  mask_w = out_shape[out_dim_size - 1];
  out_offset = categories_num * mask_h * mask_w;

  auto callback_exchange =
      std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto landmark_exchange =
      std::make_shared<LandmarkExchange>(callback_exchange);

  landmark_exchange->results.resize(landmark_exchange->batch_size);

  auto func = [&](int b) {
    post_process(out_data + b * out_offset, mask_h, mask_w, categories_num,
                 box_threshold_, pixel_threshold_, unclip_ratio_, min_size_,
                 &landmark_exchange->results[b]);
  };

  parallel_->Run(0, landmark_exchange->batch_size, 1, func);

  AmendPolygons(landmark_exchange->im_sizes, &landmark_exchange->results);

  return landmark_exchange;
}

REGISTER_LANDMARK_METHOD(dbnet, LandmarkDBNET);

}  // namespace Algorithm
