#include "waimai_plate.hpp"

#include "common/log.hpp"

namespace Algorithm {

namespace Plate {

void WaiMaiPlate::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  tron::MetaNetParam east_param;
  east_param.add_network()->CopyFrom(meta_net_param.network(0));
  east_.Setup(east_param, gpu_id);

  tron::MetaNetParam crnn_single_param;
  crnn_single_param.add_network()->CopyFrom(meta_net_param.network(1));
  crnn_.Setup(crnn_single_param, gpu_id);
}

void WaiMaiPlate::Predict(const cv::Mat &im_mat, VecBoxF *boxes) {
//  east_.Predict(im_mat, boxes);
  std::vector<std::vector<Object>> boxs;
  std::vector<cv::Mat> input;
  input.push_back(im_mat);
  east_.Predict(input,&boxs);

  std::vector<cv::Mat> plates;
  for (const auto &box :boxs[0]) {
      std::vector<cv::Point> _points;
      for (const auto &point : box.position) {
          _points.emplace_back(point.x,point.y);
      }
      const auto &rotated_rect=cv::minAreaRect(cv::Mat(_points));
      const auto &rect = SafeRect(im_mat, rotated_rect);
      plates.emplace_back(im_mat, rect);
  }

  VecString contents;
  std::vector<VecFloat> scores;
  crnn_.Predict(plates, &contents, &scores);

  int s = 0;
  for(int i=0;i<boxs.size();i++){
      boxes->push_back({});
      auto &last=boxes->back();
      last.score=boxs[0][i].score;
      last.plates.push_back({});
      auto &plate=last.plates.back();
      plate.content=contents[s];
      plate.score=scores[s].empty()?0:\
      *std::min_element(scores[s].begin(),scores[s].end());
      s++;
      AssignArray(boxs[0][i],*boxes);
  }
}


void WaiMaiPlate::AssignArray(Object &boxes,VecBoxF &res){
    res[0].xmin=std::min(boxes.position[0].x,boxes.position[3].x);
    res[0].xmax=std::max(boxes.position[1].x,boxes.position[2].x);
    res[0].ymin=std::min(boxes.position[0].y,boxes.position[1].y);
    res[0].ymax=std::max(boxes.position[2].y,boxes.position[3].y);
    Point<float > p0,p1,p2,p3;
    p0.x=boxes.position[0].x;
    p1.x=boxes.position[1].x;
    p2.x=boxes.position[2].x;
    p3.x=boxes.position[3].x;
    p0.y=boxes.position[0].y;
    p1.y=boxes.position[1].y;
    p2.y=boxes.position[2].y;
    p3.y=boxes.position[3].y;
    p0.score=boxes.score;
    p1.score=boxes.score;
    p2.score=boxes.score;
    p3.score=boxes.score;
    res[0].plates.back().points.push_back(p0);
    res[0].plates.back().points.push_back(p1);
    res[0].plates.back().points.push_back(p2);
    res[0].plates.back().points.push_back(p3);
}
const cv::RotatedRect WaiMaiPlate::Points2RotatedRect(const VecPointF &points) {
  std::vector<cv::Point> _points;
  for (auto &point : points) {
    _points.emplace_back(point.x, point.y);
  }
  return cv::minAreaRect(cv::Mat(_points));
}

const cv::Rect WaiMaiPlate::SafeRect(const cv::Mat &src,
                                     const cv::RotatedRect &src_rect) {
  const auto &bound_rect = src_rect.boundingRect();
  float tl_x = bound_rect.x > 0 ? bound_rect.x : 0;
  float tl_y = bound_rect.y > 0 ? bound_rect.y : 0;
  float br_x = (bound_rect.x + bound_rect.width) < src.cols
                   ? (bound_rect.x + bound_rect.width - 1)
                   : (src.cols - 1);
  float br_y = (bound_rect.y + bound_rect.height) < src.rows
                   ? (bound_rect.y + bound_rect.height - 1)
                   : (src.rows - 1);
  float w = br_x - tl_x + 1;
  float h = br_y - tl_y + 1;
  cv::Rect dst_rect;
  dst_rect.x = static_cast<int>(tl_x);
  dst_rect.y = static_cast<int>(tl_y);
  dst_rect.width = static_cast<int>(w);
  dst_rect.height = static_cast<int>(h);
  return dst_rect;
}

inline const cv::Mat FindNonReflectiveTransform(
    const std::vector<cv::Point2d> &source_points,
    const std::vector<cv::Point2d> &target_points) {
  CHECK_EQ(source_points.size(), target_points.size());
  CHECK_GE(source_points.size(), 2);

  int points_size = static_cast<int>(source_points.size());

  cv::Mat U(points_size * 2, 1, CV_64F), X(points_size * 2, 4, CV_64F);

  for (int n = 0; n < points_size; ++n) {
    int offset = 2 * n;

    U.at<double>(offset, 0) = source_points[n].x;
    U.at<double>(offset + 1, 0) = source_points[n].y;

    X.at<double>(offset, 0) = target_points[n].x;
    X.at<double>(offset, 1) = target_points[n].y;
    X.at<double>(offset, 2) = 1;
    X.at<double>(offset, 3) = 0;

    X.at<double>(offset + 1, 0) = target_points[n].y;
    X.at<double>(offset + 1, 1) = -target_points[n].x;
    X.at<double>(offset + 1, 2) = 0;
    X.at<double>(offset + 1, 3) = 1;
  }

  cv::Mat r = X.inv(cv::DECOMP_SVD) * U;
  cv::Mat t_inv = (cv::Mat_<double>(3, 3) << r.at<double>(0), -r.at<double>(1),
                   0, r.at<double>(1), r.at<double>(0), 0, r.at<double>(2),
                   r.at<double>(3), 1);
  cv::Mat t = t_inv.inv(cv::DECOMP_SVD);

  t = t(cv::Rect(0, 0, 2, 3)).t();

  return t;
}

inline const cv::Mat FindSimilarityTransform(
    const std::vector<cv::Point2d> &source_points,
    const std::vector<cv::Point2d> &target_points) {
  std::vector<cv::Point2d> source_points_mirror;
  source_points_mirror.reserve(source_points.size());
  for (const auto &sp : source_points) {
    source_points_mirror.emplace_back(-sp.x, sp.y);
  }

  auto trans = FindNonReflectiveTransform(source_points, target_points);
  auto trans_mirror =
      FindNonReflectiveTransform(source_points_mirror, target_points);
  trans_mirror.colRange(0, 1) *= -1;

  std::vector<cv::Point2d> trans_points, trans_points_mirror;
  cv::transform(source_points, trans_points, trans);
  cv::transform(source_points, trans_points_mirror, trans_mirror);

  double norm =
      cv::norm(cv::Mat(trans_points), cv::Mat(target_points), cv::NORM_L2);
  double norm_mirror = cv::norm(cv::Mat(trans_points_mirror),
                                cv::Mat(target_points), cv::NORM_L2);

  return norm < norm_mirror ? trans : trans_mirror;
}

const cv::Mat WaiMaiPlate::AffineCorrect(const cv::Mat &im_mat,
                                         const VecPointF &points, int dst_h,
                                         int dst_w) {
  CHECK_EQ(points.size(), 4);

  std::vector<cv::Point2d> src_points;
  for (const auto &point : points) {
    src_points.emplace_back(point.x, point.y);
  }

  std::vector<cv::Point2d> dst_points{{0, 0},
                                      {double(dst_w), 0},
                                      {double(dst_w), double(dst_h)},
                                      {0, double(dst_h)}};

  const auto &transform = FindSimilarityTransform(src_points, dst_points);

  cv::Mat aligned_plate;
  cv::warpAffine(im_mat, aligned_plate, transform, cv::Size(dst_w, dst_h));

  return aligned_plate;
}

}  // namespace Plate

}  // namespace Algorithm
