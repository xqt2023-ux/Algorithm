# Algorithm

## 概述

 - 统一算法实现，提供检测，提取(包含分类及特征)，Hoi，关键点，特征图(密度图)，OCR等算法模块，每个模块具有相对统一的对外接口
 - 对模块内部的不同算法进行抽象、封装，方便维护及增加新的算法
 - 支持c++和python两套对外接口，方便调用者使用

## 编译

 - 该工程基于cmake的构建系统，可运行 `scripts/build_shell.sh` 来快速构建工程

## 代码结构

 - 对外头文件为 `src/algorithm/algorithm.hpp`
 - 检测模块位于 `src/algorithm/detect` 目录下，实现了 `fcos`, `ssd`, `yolo`, `yolov3` 等算法
 - 提取模块位于 `src/algorithm/extract` 目录下，实现了 `feature` 等算法
 - Hoi模块位于 `src/algorithm/hoi` 目录下，实现了 `ppdm`, `qpic` 等算法
 - 关键点模块位于 `src/algorithm/landmark` 目录下，实现了 `dbnet`, `east` 等算法
 - 特征图模块位于 `src/algorithm/map` 目录下，实现了 `density` 等算法
 - OCR模块位于 `src/algorithm/ocr` 目录下，实现了 `crnn`, `satrn` 等算法
 - python模块位于 `src/python` 目录下，实现了 `pyalgorithm` 绑定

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

### 尺寸

```c++
template <typename T>
class Size {
 public:
  Size() = default;
  Size(T w_t, T h_t) : w(w_t), h(h_t) {}
  T w = 0, h = 0;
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

### 关系

```c++
template <typename T>
class Rel {
 public:
  Rel() = default;
  Rel(Box<T> box_sub_t, Box<T> box_obj_t) : box_sub(box_sub_t), box_obj(box_obj_t) {}

  Box<T> box_sub, box_obj;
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
  Argument();

  template <typename T>
  explicit Argument(const T& def);

  Argument(const Argument& argument);

  Argument& operator=(const Argument& argument);

  Argument Merge(const Argument& argument, bool overwrite = true);

  bool HasArgument(const std::string& name) const;

  template <typename T>
  T GetSingleArgument(const std::string& name, const T& default_value) const;
  template <typename T>
  std::vector<T> GetRepeatedArgument(const std::string& name,
                                     const std::vector<T>& default_value = {}) const;

  template <typename T>
  void AddSingleArgument(const std::string& name, const T& value);
  template <typename T>
  void AddRepeatedArgument(const std::string& name, const std::vector<T>& value);

  friend std::ostream& operator<<(std::ostream& os, const Argument& argument);

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_ = nullptr;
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

  virtual void Run(const std::vector<const void*> inputs, std::vector<void*> outputs) = 0;
};
```

### 性能分析接口

```c++
class IProfiler {
 public:
  virtual ~IProfiler() = default;

  virtual void tic(const std::string& profile_name) = 0;
  virtual void toc(const std::string& profile_name) = 0;
};
```

## 帮助函数定义

### 获得版本信息

```c++
void Version(std::string& str, std::string& hash);
```

### 二进制数据读取

```c++
bool ReadBinaryFile(const std::string& binary_file, std::vector<char>* binary_data);
```

### 网络参数序列化

```c++
template <typename T>
std::vector<char> ParamToBuffer(const T& param);
```

### 网络参数反序列化

```c++
template <typename T>
std::shared_ptr<void> BufferToParam(const std::vector<char>& buffer, const std::string& type);
```

## 模块入口

```c++
template <typename Impl>
class ModuleHandle {
 public:
  ModuleHandle(const void* meta_net_data, int meta_net_data_size, const Argument& argument);

  template <typename... Args>
  void Run(Args&&... args);

 private:
  std::shared_ptr<Impl> impl_ = nullptr;
};

class DetectModule;
class ExtractModule;
class HoiModule;
class LandmarkModule;
class MapModule;
class OCRModule;

using Detect = ModuleHandle<DetectModule>;
using Extract = ModuleHandle<ExtractModule>;
using Hoi = ModuleHandle<HoiModule>;
using Landmark = ModuleHandle<LandmarkModule>;
using Map = ModuleHandle<MapModule>;
using OCR = ModuleHandle<OCRModule>;
```

 - `ModuleHandle` 为模板类，通过 `IMPL` 方法隐藏具体实现
 - 调用者需要使用 `DetectModule`, `ExtractModule`, `HoiModule`, `LandmarkModule`, `MapModule`, `OCRModule` 等实现类作为 `ModuleHandle` 的模板参数来实例化对应的模块
 - 所有调用入口为 `ModuleHandle` 中的 `Run` 函数，该函数为不定长模板函数，每个模块支持的模板参数个数及类型都不相同
 - 所有模块均支持如下的 `Run` 函数:
   - `Run<const std::string&, const std::shared_ptr<IPipeLine>&>("SetPipeLine", pipeline)`
   - `Run<const std::string&, const std::function<std::shared_ptr<IPipeLine>()>&>("SetPipeLine", pipeline)`
   - `Run<const std::string&, const std::shared_ptr<IProfiler>&>("SetProfiler", profiler)`
   - `Run<const std::string&, Argument&>("GetNetworkArgument", network_argument)`
   - `Run<const std::string&, VecString&>("GetNetworkInputNames", network_input_names)`
   - `Run<const std::string&, VecString&>("GetNetworkInputTypes", network_input_types)`
   - `Run<const std::string&, std::vector<VecInt>&>("GetNetworkInputShapes", network_input_shapes)`
   - `Run<const std::string&, std::string&>("GetStats", stats)`

### 检测模块

 - 使用 `ModuleHandle<DetectModule>` 来实例化
 - `Run` 函数接受如下类型的入参:
    - `Run<const std::vector<cv::Mat>&, std::vector<VecBoxF>&>`

### 提取模块

 - 使用 `ModuleHandle<ExtractModule>` 来实例化
 - `Run` 函数接受如下类型的入参:
    - `Run<const cv::Mat&, const VecBoxF&,
           std::vector<std::map<std::string, VecFloat>>&, std::vector<std::map<std::string, VecInt>>&>`
    - `Run<const std::vector<cv::Mat>&,
           std::vector<std::map<std::string, VecFloat>>&, std::vector<std::map<std::string, VecInt>>&>`

### Hoi模块

 - 使用 `ModuleHandle<HoiModule>` 来实例化
 - `Run` 函数接受如下类型的入参:
    - `Run<const std::vector<cv::Mat>&, std::vector<VecRelF>&>`

### 关键点模块

 - 使用 `ModuleHandle<LandmarkModule>` 来实例化
 - `Run` 函数接受如下类型的入参:
    - `Run<const cv::Mat&, const VecBoxF&, std::vector<VecPolygonF>&>`
    - `Run<const std::vector<cv::Mat>&, std::vector<VecPolygonF>&>`

### 特征图模块

 - 使用 `ModuleHandle<MapModule>` 来实例化
 - `Run` 函数接受如下类型的入参:
    - `Run<const cv::Mat&, const VecBoxF&, std::vector<cv::Mat>&>`
    - `Run<const std::vector<cv::Mat>&, std::vector<cv::Mat>&>`

### OCR模块

 - 使用 `ModuleHandle<OCRModule>` 来实例化
 - `Run` 函数接受如下类型的入参:
    - `Run<const cv::Mat&, const VecBoxF&,
           VecString&, std::vector<VecFloat>&, std::vector<std::map<std::string, VecFloat>>&>`
    - `Run<const std::vector<cv::Mat>&,
           VecString&, std::vector<VecFloat>&, std::vector<std::map<std::string, VecFloat>>&>`

## 自定义预处理

 - 调用者实现的预处理方法必须继承于 `IPipeLine` 基类，并实现 `IPipeLine` 中的纯虚函数
 - `IPipeLine` 中的 `Run` 函数输入向量中的指针必须为 `cv::Mat` 类型，并且其数值类型为 `CV_8UC1` 或者 `CV_8UC3`
 - `IPipeLine` 中的 `Run` 函数输出向量中的指针必须为 `void` 类型，并且其数值类型为网络输入需要的类型 `float` 或者 `uint8`
 - 使用 `ModuleHandle` 中的公共 `Run` 函数来设置自定义预处理实例或者创建函数

## PyAlgorithm

### 编译安装

```shell script
python setup.py install
```

### 加载模型

 - 使用 `pyalgorithm` 初始化一个 `ModuleHandle`，其输入为模型文件路径
 - `ModuleHandle` 支持 `load_detect`, `load_extract`, `load_hoi`, `load_landmark`, `load_map`, `load_ocr` 等方法加载不同类别的模型
 - 所有方法均支持如下参数:
   - `enable_profiler`: 打开性能测试
   - `net_id`: 模型id
   - `method`: 模型方法，比如分类的 `classify`，检测的 `general` 等
   - `backend_type`: 后端推理引擎，比如 `Native`
   - `device_id`: 推理设备id
   - `max_batch_size`: 推理支持的最大 `batch_size`

```python
import pyalgorithm

module_handle = pyalgorithm.ModuleHandle('squeezenet_v1.1_merged.tronmodel')

module = module_handle.load_extract(
    enable_profiler=True,
    net_id=0,
    method='classify',
    backend_type='Native',
    device_id=0,
    max_batch_size=4
)
```

### 设置自定义预处理

  - 调用者可以设置支持 `callable` 的 `python` 对象或函数，来作为自定义预处理
  - 如果调用者没有设置，则使用内置的预处理函数

```python
class PipelineClass:
    def __call__(self, img):
        return cv2.resize(img, (224, 224)).transpose(2, 0, 1).astype(np.float32)

def pipeline_func(img):
    return cv2.resize(img, (224, 224)).transpose(2, 0, 1).astype(np.float32)

module.set_pipeline(pipeline=PipelineClass()) # callable 对象
module.set_pipeline(pipeline=pipeline_func) # callable 函数
module.set_pipeline(pipeline=lambda img: cv2.resize(img, (224, 224)).transpose(2, 0, 1).astype(np.float32)) # callable lambda 表达式
```

### 推理

 - 输入为一组图片，数据类型为 `uint8`，数据格式为 `(h, w, c)`
 - 输出结果需要根据模型的对应类别去解析
   - 检测: `list(list(Box))`
   - 提取: `list(map(str, list(float))`
   - Hoi: `list(list(Rel))`
   - 关键点: `list(list(Polygon))`
   - 特征图: `list(list(float))`
   - OCR: `list(tuple(str, list(float), map(str, list(float)))`

```python
result = module.run(data=[cv2.imread('cat.jpg')])
```

### 内置属性和帮助函数

```python
# 查看版本信息
print(pyalgorithm.__version__)

# 查看所有支持的方法
print(pyalgorithm.__methods__)

# 获得模型的内置参数
print(module.get_network_argument())

# 获得推理的性能数据，需要在加载模型时设置 enable_profiler=True
print(module.get_stats())
```
