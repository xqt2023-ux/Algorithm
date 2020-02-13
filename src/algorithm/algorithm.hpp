#ifndef SRC_ALGORITHM_ALGORITHM_HPP
#define SRC_ALGORITHM_ALGORITHM_HPP

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "proto/tron.pb.h"

namespace Algorithm {

template <typename T>
class Point {
 public:
  Point() = default;
  Point(T x_t, T y_t, float score_t = -1) : x(x_t), y(y_t), score(score_t) {}
  T x = 0, y = 0;
  float score = -1;
};

template <typename T>
class Rect {
 public:
  Rect() = default;
  Rect(T x_t, T y_t, T w_t, T h_t) : x(x_t), y(y_t), w(w_t), h(h_t) {}
  T x = 0, y = 0, w = 0, h = 0;
};

template <typename T>
class Box {
 public:
  Box() = default;
  Box(T xmin_t, T ymin_t, T xmax_t, T ymax_t)
      : xmin(xmin_t), ymin(ymin_t), xmax(xmax_t), ymax(ymax_t) {}

  Rect<int> RectInt() const {
    return Rect<int>(xmin, ymin, xmax - xmin, ymax - ymin);
  }
  Rect<float> RectFloat() const {
    return Rect<float>(xmin, ymin, xmax - xmin, ymax - ymin);
  }

  T xmin = 0, ymin = 0, xmax = 0, ymax = 0;
  float score = 0;
  int label = -1;
};

using PointI = Point<int>;
using PointF = Point<float>;
using RectI = Rect<int>;
using RectF = Rect<float>;
using BoxI = Box<int>;
using BoxF = Box<float>;

using VecPointI = std::vector<PointI>;
using VecPointF = std::vector<PointF>;
using VecRectI = std::vector<RectI>;
using VecRectF = std::vector<RectF>;
using VecBoxI = std::vector<BoxI>;
using VecBoxF = std::vector<BoxF>;

using VecChar = std::vector<char>;
using VecUChar = std::vector<unsigned char>;
using VecBool = std::vector<bool>;
using VecInt = std::vector<int>;
using VecFloat = std::vector<float>;
using VecDouble = std::vector<double>;
using VecString = std::vector<std::string>;

}  // namespace Algorithm

namespace Algorithm {

cv::Mat PerspectiveAlignment(const cv::Mat &im_mat,
                             const std::vector<cv::Point2f> &points, int dst_h,
                             int dst_w);

}  // namespace Algorithm

namespace Algorithm {

class Argument {
 public:
  Argument() = default;

  const std::map<std::string, tron::Argument> &GetArguments() const;

  template <typename T>
  void AddSingleArgument(const std::string &name, const T &value);
  template <typename T>
  void AddRepeatedArgument(const std::string &name,
                           const std::vector<T> &value);

 private:
  std::map<std::string, tron::Argument> arguments_;
};

class DetectMethod;

class Detect {
 public:
  Detect(const tron::MetaNetParam &meta_net_param, const Argument &arguments);

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<VecBoxF> *Gboxes);

 private:
  std::shared_ptr<DetectMethod> method_ = nullptr;
};

class ExtractMethod;

class Extract {
 public:
  Extract(const tron::MetaNetParam &meta_net_param, const Argument &arguments);

  void Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
               std::vector<std::map<std::string, VecFloat>> *Gvalues);

  void Predict(const std::vector<cv::Mat> &im_mats,
               std::vector<std::map<std::string, VecFloat>> *Gvalues);

 private:
  std::shared_ptr<ExtractMethod> method_ = nullptr;
};

class OCRMethod;

class OCR {
 public:
  OCR(const tron::MetaNetParam &meta_net_param, const Argument &arguments);

  void Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
               VecString *Gcontents, std::vector<VecFloat> *Gscores);

  void Predict(const std::vector<cv::Mat> &im_mats, VecString *Gcontents,
               std::vector<VecFloat> *Gscores);

 private:
  std::shared_ptr<OCRMethod> method_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_ALGORITHM_HPP
