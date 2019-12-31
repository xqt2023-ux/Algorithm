##  Algorithm SDK

##  一、Common类定义

1.点的类定义

```c++
template <class Dtype>
class Point {
 public:
  Point() = default;
  Point(Dtype x_t, Dtype y_t, float score_t = -1)
      : x(x_t), y(y_t), score(score_t) {}
  Point(const Point<int> &p) : x(p.x), y(p.y), score(p.score) {}
  Point(const Point<float> &p) : x(p.x), y(p.y), score(p.score) {}
  Dtype x = 0, y = 0;
  float score = -1;
};
```

2.框的类定义

```c++
template <class Dtype>
class Rect {
 public:
  Rect() = default;
  Rect(Dtype x_t, Dtype y_t, Dtype w_t, Dtype h_t)
      : x(x_t), y(y_t), w(w_t), h(h_t) {}
  Rect(const Rect<int> &rect) : x(rect.x), y(rect.y), w(rect.w), h(rect.h) {}
  Rect(const Rect<float> &rect) : x(rect.x), y(rect.y), w(rect.w), h(rect.h) {}
  Dtype x = 0, y = 0, w = 0, h = 0;
};
```

3.物体(车,号牌)的类定义

```c++
class Object{
public:
    Object(std::vector<Point<float>> p,std::map<std::string,float> a,std::vector<std::string> c)
    :position(std::move(p)),attribute(std::move(a)),content(std::move(c)){};
    std::vector<Point<float>> position;
    float score;
    int label;
    std::map<std::string,float> attribute;
    std::vector<std::string> content;
};
```

4.输入图像结构定义

```c++
typedef shared_ptr<Mat> Mat_Ptr;
typedef vector<Mat_Ptr> VecMat;
```

5.号牌类的定义

```c++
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
```

## 二 、基础类(检测/分类/OCR)

## 2.1 Object Detect

通用检测类接口

```c++
class DetectModule {
 public:
  DetectModule() = default;

  ~DetectModule();

 public:
  //根据meata_net_param模型属性选择对应算法
  void Setup(const tron::MetaNetParam &meta_net_param, string &config,
             int gpu_id, int &code);

  //传入图像列表，通过images_boxes返回object所在区域
  void Process(VecMat &images, vector<std::vector<Algorithm::RectInfo>> &images_boxes,
               int &code);
  //传入图像和rois，通过images_boxes返回object所在区域
 void ProcessROIs(VecMat &images, std::vector<cv::Rect> rois,
                              vector<std::vector<Algorithm::RectInfo>> &images_boxes,
                              int &code);

  void Release();

 public:
  Config config_;

 private:
  std::shared_ptr<void> engine_ = nullptr;
};
```

## 2.2 Classfiy

分类基类

```c++
class Classify {
public:
    Classify();
		//Setup函数用来指定模型文件，gpu_id指定gpu
    void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

    //im_mats为输入图像列表，types为返回的类型置信度
    void Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::vector<float>> &types);

private:

    ClassifyImpl *impl;
};
```

## 2.3 OCR

```c++
class CRNN{
public:
    CRNN();
	 //Setup函数用来指定模型文件，gpu_id指定gpu
    void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
    //im_mats为输入图像列表，contents为返回的文本内容，scores为对应文字的 置信度
    void Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::string> *contents,
                 std::vector<std::vector<float >> *scores);

private:
    CRNNImpl *impl;
};
```

## 三、业务层(外卖、车辆号码识别/交通信号灯识别/属性识别)

## 3.1 Plate  

1.机动车号牌检测类

2.外卖号牌检测类

```c++
class WaiMaiPlate {
 public:
  //Setup函数用来指定模型文件，gpu_id指定gpu
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
  
	//im_mat为输入图像，boxes为需要返回的号牌信息
  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

 private:
  const cv::RotatedRect Points2RotatedRect(const VecPointF &points);

  const cv::Rect SafeRect(const cv::Mat &src, const cv::RotatedRect &src_rect);

  const cv::Mat AffineCorrect(const cv::Mat &im_mat, const VecPointF &points,
                              int dst_h, int dst_w);
  void AssignArray(Object &boxes,VecBoxF &res);

  Detect::EAST east_;
  OCR::CRNN crnn_;
};
```

## 3.2 Traffic Light

交通信号灯类

```c++
class TrafficLightRecog {
public:
    static std::vector<TrafficLightColor> Colors(const std::vector<VecFloat>& scores);
public:
    TrafficLightRecog()=default;
     //Setup函数用来指定模型文件，gpu_id指定gpu
    void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
    //im_mat为输入图像，boxes为需要返回的信号灯信息，scores为信号灯返回置信度
    void Predict(const cv::Mat &im_mat, const Algorithm::VecBoxF &boxes,
                 std::vector<VecFloat> *scores);
    //与上述函数区别是使用vector封装了一层
    void Predict(const Algorithm::VecMat &im_mats, const Algorithm::VecBoxF &boxes,
                 std::vector<VecFloat> *scores);

private:
    void Process(const VecFloat &in_data, const VecInt &in_shape,
                 std::vector<VecFloat> *scores);

    Shadow::Network net_;
    VecFloat in_data_;
    VecInt in_shape_;
    std::string in_str_, prob_str_;
    int num_classes_, in_num_, in_c_, in_h_, in_w_;
    VecInt resize_shape_;
};
```

## 3.3 Attribute

1.车辆属性类

```c++
class VehicleAttributeModule {
 public:
  VehicleAttributeModule() = default;

  ~VehicleAttributeModule();

 public:
  //Setup函数用来指定模型文件，gpu_id指定gpu,config为配置文件，code为返回状态
  void Setup(const tron::MetaNetParam &meta_net_param, string &config,
             int gpu_id, int &code);

  //im_mat为输入图像，boxes为车辆返回框
  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);
  
  //im_mat为输入图像列表，boxes为车辆返回框列表
  void Predict(const VecMat &vec_mat, vector<VecBoxF> *vec_boxes);


  void Release();

 public:
  Config config_;

 private:
  std::shared_ptr<void> engine_ = nullptr;
  void Process(VecMat &images, vector<std::vector<Det::RectInfo>> &images_boxes,
               vector<std::vector<AttributeInfos>> &attributes, int &code);
};
```

2.外卖属性类

```c++
class WaiMaiAttributeModule {
 public:
  WaiMaiAttributeModule() = default;

  ~WaiMaiAttributeModule();

 public:
  //Setup函数用来指定模型文件，gpu_id指定gpu,config为配置文件，code为返回状态
  void Setup(const tron::MetaNetParam &meta_net_param, string &config,
             int gpu_id, int &code);
  //im_mat为输入图像，boxes为外卖返回框
  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

  void Release();

 public:
  Config config_;

 private:
  std::shared_ptr<void> engine_ = nullptr;
  void Process(VecMat &images, vector<std::vector<Det::RectInfo>> &images_boxes,
               vector<std::vector<AttributeInfo>> &attributes, int &code);


};
```