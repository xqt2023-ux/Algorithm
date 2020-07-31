# Algorithm

## 概述

 - 统一算法实现，提供检测，提取(包含分类及特征)，关键点，特征图(密度图)，OCR等算法模块，每个模块具有相对统一的对外接口
 - 对模块内部的不同算法进行抽象、封装，方便维护及增加新的算法
 - 支持c++和python两套对外接口，方便调用者使用

## 编译

 - 该工程基于cmake的构建系统，可运行 `scripts/build_shell.sh` 来快速构建工程

## 代码结构

 - 对外头文件为 `src/algorithm/algorithm.hpp`
 - 公共组件位于 `src/common` 目录下，实现了 `allocator`, `helper`, `io`, `registry` 等组件
 - python模块位于 `src/python` 目录下，实现了 `pyalgorithm` 绑定
 - 检测模块位于 `src/algorithm/detect` 目录下，实现了 `ssd`, `yolo` 等算法
 - 提取模块位于 `src/algorithm/extract` 目录下，实现了 `feature` 等算法
 - 关键点模块位于 `src/algorithm/landmark` 目录下，实现了 `east` 等算法
 - 特征图模块位于 `src/algorithm/map` 目录下，实现了 `density` 等算法
 - OCR模块位于 `src/algorithm/ocr` 目录下，实现了 `crnn` 等算法

## 类定义

### 点

```c++
template <typename T>
class Point {
 public:
  Point() = default;
  Point(T x_t, T y_t, float score_t = -1) : x(x_t), y(y_t), score(score_t) {}
  T x = 0, y = 0;
  float score = -1;
};
```

### 矩形

```c++
template <typename T>
class Rect {
 public:
  Rect() = default;
  Rect(T x_t, T y_t, T w_t, T h_t) : x(x_t), y(y_t), w(w_t), h(h_t) {}
  T x = 0, y = 0, w = 0, h = 0;
};
```

### 框

```c++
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
```

### 多边形

```c++
template <typename T>
class Polygon {
 public:
  Polygon() = default;
  explicit Polygon(const std::vector<Point<T>>& points_t) : points(points_t) {}
  Polygon(const std::vector<T>& x_t, const std::vector<T>& y_t) {
    for (int n = 0; n < std::min(x_t.size(), y_t.size()); ++n) {
      points.emplace_back(x_t[n], y_t[n]);
    }
  }

  template <typename V>
  Box<V> box() const {
    Box<V> box;
    if (!points.empty()) {
      box.xmin = points[0].x, box.ymin = points[0].y;
      box.xmax = points[0].x, box.ymax = points[0].y;
      for (const auto& point : points) {
        box.xmin = std::min(box.xmin, point.x);
        box.ymin = std::min(box.ymin, point.y);
        box.xmax = std::max(box.xmax, point.x);
        box.ymax = std::max(box.ymax, point.y);
      }
      box.score = score;
      box.label = label;
    }
    return box;
  }

  std::vector<Point<T>> points;
  float score = 0;
  int label = -1;
};
```

### 参数

```c++
class Argument {
 public:
  Argument() = default;

  template <typename T>
  explicit Argument(const T& def);

  bool HasArgument(const std::string& name) const;

  template <typename T>
  T GetSingleArgument(const std::string& name, const T& default_value) const;
  template <typename T>
  std::vector<T> GetRepeatedArgument(
      const std::string& name,
      const std::vector<T>& default_value = std::vector<T>()) const;

  template <typename T>
  void AddSingleArgument(const std::string& name, const T& value);
  template <typename T>
  void AddRepeatedArgument(const std::string& name,
                           const std::vector<T>& value);

  const std::map<std::string, tron::Argument>& GetArguments() const;

 private:
  std::map<std::string, tron::Argument> arguments_;
};
```

### 预处理接口

```c++
class IPipeLine {
 public:
  virtual ~IPipeLine() = default;

  virtual std::string Name() const = 0;

  virtual int NumInput() const = 0;
  virtual int NumOutput() const = 0;

  virtual void Run(const std::vector<const void*> inputs,
                   std::vector<void*> outputs) = 0;

  virtual bool CanRunAsync() const { return true; }
};
```

## 帮助函数定义

### 序列化数据读取

```c++
bool ReadProtoFromBinaryFile(const std::string &proto_file,
                             google::protobuf::Message *proto);

bool ReadProtoFromArray(const void *proto_data, int proto_size,
                        google::protobuf::Message *proto);
```

### 图像变换

```c++
template <typename T>
cv::Mat PerspectiveAlignment(const cv::Mat &im_mat,
                             const std::vector<Point<T>> &points, int dst_h,
                             int dst_w);
```

## 模块入口

```c++
template <typename Impl>
class ModuleHandle {
 public:
  ModuleHandle(const tron::MetaNetParam& meta_net_param,
               const Argument& arguments);

  template <typename... Args>
  void Run(Args&&... args);

 private:
  std::shared_ptr<Impl> impl_ = nullptr;
};

class DetectModule;
class ExtractModule;
class LandmarkModule;
class MapModule;
class OCRModule;

using Detect = ModuleHandle<DetectModule>;
using Extract = ModuleHandle<ExtractModule>;
using Landmark = ModuleHandle<LandmarkModule>;
using Map = ModuleHandle<MapModule>;
using OCR = ModuleHandle<OCRModule>;
```

 - `ModuleHandle` 为模板类，通过 IMPL 方法隐藏具体实现，使用 `tron::MetaNetParam` 及 `Argument` 作为构造函数入参
 - 调用者需要使用 `DetectModule`, `ExtractModule`, `LandmarkModule`, `MapModule`, `OCRModule`等实现类作为 `ModuleHandle` 的模板参数来实例化对应的模块
 - 所有调用入口为 `ModuleHandle` 中的 `Run` 函数，该函数为不定长模板函数，每个模块支持的模板参数个数及类型都不相同
 - 所有模块均支持如下的 `Run` 函数:
   - `Run<const std::string&, const std::shared_ptr<IPipeLine>&>("SetPipeLine", pipeline)`
   - `Run<const std::string&, std::vector<VecInt>&>("GetNetworkInputShapes", network_input_shapes)`
   - `Run<const std::string&, std::string&>("GetStats", stats)`

### 检测模块

 - 使用 `ModuleHandle<DetectModule>` 来实例化
 - `Run` 函数接受如下类型的入参
    - `Run<const std::vector<cv::Mat> &, std::vector<VecBoxF> &>`

### 提取模块

 - 使用 `ModuleHandle<ExtractModule>` 来实例化
 - `Run` 函数接受如下类型的入参
    - `Run<const cv::Mat &, const VecBoxF &, std::vector<std::map<std::string, VecFloat>> &>`
    - `Run<const std::vector<cv::Mat> &, std::vector<std::map<std::string, VecFloat>> &>`

### 关键点模块

 - 使用 `ModuleHandle<LandmarkModule>` 来实例化
 - `Run` 函数接受如下类型的入参
    - `Run<const cv::Mat &, const VecBoxF &, std::vector<VecPolygonF> &>`
    - `Run<const std::vector<cv::Mat> &, std::vector<VecPolygonF> &>`

### 特征图模块

 - 使用 `ModuleHandle<MapModule>` 来实例化
 - `Run` 函数接受如下类型的入参
    - `Run<const cv::Mat &, const VecBoxF &, std::vector<cv::Mat> &>`
    - `Run<const std::vector<cv::Mat> &, std::vector<cv::Mat> &>`

### OCR模块

 - 使用 `ModuleHandle<OCRModule>` 来实例化
 - `Run` 函数接受如下类型的入参
    - `Run<const cv::Mat &, const VecBoxF &, VecString &, std::vector<VecFloat> &>`
    - `Run<const std::vector<cv::Mat> &, VecString &, std::vector<VecFloat> &>`

## 自定义预处理

 - 调用者实现的预处理方法必须继承于 `IPipeLine` 基类，并实现 `IPipeLine` 中的纯虚函数
 - `IPipeLine` 中的 `Run` 函数输入、输出向量中的指针必须为 `cv::Mat` 类型，并且其数值类型为 `CV_8UC1` 或者 `CV_8UC3`
 - 使用 `ModuleHandle` 中的公共 `Run` 函数来设置自定义预处理实例，可以参考如下范例

```c++
class CustomPipeLine : public IPipeLine {
 public:
  CustomPipeLine(int height, int width, bool is_bgr = true)
      : height_(height), width_(width), is_bgr_(is_bgr) {}

  std::string Name() const override { return "CustomPipeLine"; };

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const cv::Mat*>(inputs[0]);
    auto& im_dst = *static_cast<cv::Mat*>(outputs[0]);

    CHECK(!im_src.empty());
    CHECK(im_src.type() == CV_8UC1 || im_src.type() == CV_8UC3);

    cv::resize(im_src, im_dst, cv::Size(width_, height_));

    if (!is_bgr_ && im_src.channels() == 3) {
      cv::cvtColor(im_dst, im_dst, cv::COLOR_BGR2RGB);
    }
  }

 private:
  int height_, width_;
  bool is_bgr_;
};

extract.Run<const std::string&, const std::shared_ptr<IPipeLine>&>(
    "SetPipeLine", std::make_shared<CustomPipeLine>(224, 224));
```
