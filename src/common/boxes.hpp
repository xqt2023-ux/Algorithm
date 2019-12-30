#ifndef SRC_COMMON_BOXES_HPP
#define SRC_COMMON_BOXES_HPP

#include "type.hpp"

namespace Algorithm {

struct Attr{
  int   type  = -1;
  float score =  0;
};

template <class Dtype>
struct PlateInfo{
  typedef Point<Dtype> PointT;
  typedef std::vector<PointT>    VecPointT;
  VecPointT points;
  int   label = -1;
  float score =  0;
  std::string content;

  PlateInfo()=default;
  explicit PlateInfo(const VecPointT &points): points(points),label(-1),score(0){}
};

template <class Dtype>
class Box {
 public:
  Box() = default;
  Box(Dtype xmin_t, Dtype ymin_t, Dtype xmax_t, Dtype ymax_t)
      : xmin(xmin_t), ymin(ymin_t), xmax(xmax_t), ymax(ymax_t), tracker_counter(0) {}

    Rect<int> RectInt() const {
    return Rect<int>(xmin, ymin, xmax - xmin, ymax - ymin);
  }
    Rect<float> RectFloat() const {
    return Rect<float>(xmin, ymin, xmax - xmin, ymax - ymin);
  }
    Point<float> CenterFloat() const {
    return Point<float>((xmin+xmax)/2, (ymin+ymax)/2);
  }
    bool IsCover(const Point<float> point) const {
    return  point.x >= xmin && 
          point.x <= xmax &&
          point.y >= ymin && 
          point.y <= ymax;
  }

  Dtype xmin = 0, ymin = 0, xmax = 0, ymax = 0;
  float score = 0;
  int label = -1, uid = -1, violate_type = 0;
  mutable int violate_state = 0;

  std::vector<PlateInfo<Dtype>>  plates;
  Attr                           attr_type;
  Attr                           attr_direction;
  int                            tracker_counter=0;
};

using BoxI = Box<int>;
using BoxF = Box<float>;

using VecBoxI = std::vector<BoxI>;
using VecBoxF = std::vector<BoxF>;

namespace Boxes {

template <typename Dtype>
void Clip(const Box<Dtype> &box, Box<Dtype> *clip_box, Dtype min, Dtype max);

template <typename Dtype>
Dtype Size(const Box<Dtype> &box);

template <typename Dtype>
float Intersection(const Box<Dtype> &box_a, const Box<Dtype> &box_b);

template <typename Dtype>
float Union(const Box<Dtype> &box_a, const Box<Dtype> &box_b);

template <typename Dtype>
float IoU(const Box<Dtype> &box_a, const Box<Dtype> &box_b);

template <typename Dtype>
std::vector<Box<Dtype>> NMS(const std::vector<Box<Dtype>> &boxes,
                            float iou_threshold);
template <typename Dtype>
std::vector<Box<Dtype>> NMS(const std::vector<std::vector<Box<Dtype>>> &Gboxes,
                            float iou_threshold);

template <typename Dtype>
void Smooth(const Box<Dtype> &old_box, Box<Dtype> *new_box, float smooth);
template <typename Dtype>
void Smooth(const std::vector<Box<Dtype>> &old_boxes,
            std::vector<Box<Dtype>> *new_boxes, float smooth);

template <typename Dtype>
void Amend(std::vector<std::vector<Box<Dtype>>> *Gboxes, const VecRectF &crops,
           int height = 1, int width = 1);

}  // namespace Boxes

}  // namespace TAD

#endif  // SRC_COMMON_BOXES_HPP
