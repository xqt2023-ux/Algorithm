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

  template <typename V>
  Rect<V> rect() const {
    return Rect<V>(xmin, ymin, xmax - xmin, ymax - ymin);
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

class DetectModule;
class ExtractModule;
class OCRModule;

template <typename Impl>
class ModuleHandle {
 public:
  ModuleHandle(const tron::MetaNetParam &meta_net_param,
               const Argument &arguments);

  template <typename... Args>
  void Run(Args &&... args);

 private:
  std::shared_ptr<Impl> impl_ = nullptr;
};

using Detect = ModuleHandle<DetectModule>;
using Extract = ModuleHandle<ExtractModule>;
using OCR = ModuleHandle<OCRModule>;

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_ALGORITHM_HPP
