# 结构体定义

## 1.物体结构体定义

其中：pos为物体左上，右上，右下，右下四个点的位置；label为物体检测标签；score为物体检测置信度；attr和attr_score为物体属性及其置信度；plate为物体号牌信息；keypoints为物体关键点信息；分别可以使用物体的边界框box和边界点quad来初始化物体的位置信息；getBox可以返回物体所在边界框信息

```c++
class Object{
public:
    std::vector<cv::Point2f> pos;
    int label;
    float score;
    std::unordered_map<std::string,std::vector<std::string>> attr;
    std::unordered_map<std::string,std::vector<float>> attr_score;
    std::vector<Plate> plate;
    std::vector<cv::Point2f> keypoints;
    Object(Boxes &box){
        label=box.label;
        score=box.score;
        pos.clear();
        pos.push_back(cv::Point2f(box.x1,box.y1));
        pos.push_back(cv::Point2f(box.x2,box.y1));
        pos.push_back(cv::Point2f(box.x2,box.y2));
        pos.push_back(cv::Point2f(box.x1,box.y1));
    }

    Object(Quad &quad){
        pos.clear();
        for(int i=0;i<4;i++){
            pos.push_back(quad.p[i]);
        }
    }

    cv::Rect getBox(){
        return cv::Rect(pos[0].x,pos[0].y,pos[2].x-pos[2].x,pos[2].y-pos[2].y);
    }
};
```

## 2.框的结构体定义

(x1,y1),(x2,y2)为物体左上和右下角点，Intersection 返回框a和框b交接框；area返回框的面积；IOU为框间的交/补面积，反映检测准确度；NMS使用 阈值为threshold的阈值来对检测到的边界框进行筛选

```c++
class Boxes{
public:
    float x1,x2,y1,y2;
    float score;
    int label;

    float BorderOverlap(float a1,float a2, float b1,float b2){
        auto left = a1 > b1 ? a1 : b1, right = a2 < b2 ? a2 : b2;
        return right - left;
    } 

    float Intersection(Boxes &a,Boxes &b){
        auto width = BorderOverlap(a.x1, a.x2, b.x1, b.x2);
        auto height = BorderOverlap(a.y1, a.y2, b.y1, b.y2);
        if (width < 0 || height < 0) return 0;
            return width * height;
    }

    float area(){
        return (x2-x1)*(y2-y1);
    }

    float IOU(Boxes &a,Boxes &b){
        return a.area()+b.area()-Intersection(a,b);
    }
    static std::vector<Boxes> NMS(std::vector<Boxes> & box,float threshold)
    {
        return box;
    }
};
```

## 3.四边形的结构体定义

p表示四边形的四角

```c++
class Quad{
public:
    cv::Point2f p[4];
};
```

## 4.车辆/外卖号牌的结构体定义

pos为号牌的位置信息，content为号牌信息，scores为号牌置信度，以字符为单位，attr和attr_scores为号牌的属性及其属性得分；setPos可以设置号牌的位置信息 ；setContent可以设置号牌的内容信息

```c++
class Plate{
public:
    std::vector<cv::Point2f> pos;
    std::string content;
    std::vector<float> scores;
    std::unordered_map<std::string,std::vector<std::string>> attr;
    std::unordered_map<std::string,std::vector<float>> attr_scores;
    int label;
    Plate()= default;

    void setPos(std::vector<cv::Point2f> position){
        for(auto p:position){
            pos.push_back(p);
        }
    }

    void setContent(const std::string &s){
        content=s;
    }

};
```

## 5.矩形框的定义

使用边界框的左上角和宽、高表示框

```c++
class RectF{

public:
    float x,y,w,h;
    RectF(float x_,float y_,float w_,float h_):x(x_),y(y_),w(w_),h(h_){}
    RectF(const cv::Rect &rect){
        x=rect.x,y=rect.y,w=rect.width,h=rect.height;
    }
};
```

## 6.交通信号灯结构体的定义

枚举类型表示各类信号灯

```c++
enum TrafficLightColor {
    kColorEmpty = 0,
    kColorGreen = 1,
    kColorRed = 2,
    kColorYellow = 3,
    kColorBlack = 4
};
```

# Classify Common

在Algorithm的Classify命名空间中定义了Classify 类，使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

有三类接口可供调用，分别为对应单幅图像和单感兴趣区域，返回该幅图像各类别置信度；单幅图像和多感兴趣区域，返回该幅图像多感兴趣区域各类别置信度；多幅图像，返回多幅图像的各类别置信度

其中impl为检测实现对象，通过隐藏封装，用户可以方便的使用我们的检测类

```c++
namespace Algorithm {
namespace Classify{
        class ClassifyImpl;

        class Classify {
        public:
            Classify();

            void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);


            void Predict(const cv::Mat &img,std::vector<float> &types);

            void Predict(const cv::Mat &img,const std::vector<cv::Rect> &rois,std::vector<std::vector<float>> &types);
            void Predict(const std::vector<cv::Mat> &im_mat,std::vector<std::vector<float>> &types);
        private:
            ClassifyImpl *impl;
        };
    }
}
```

# Detect Common

## LocalMethod检测基类

在Algorithm的Detect命名空间中定义了LocalMethod 类，使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

有三类接口可供调用，分别为对应单幅图像和单感兴趣区域，返回该幅图像中物体位置信息；单幅图像和多感兴趣区域，返回该幅图像多感兴趣区域物体位置信息；多幅图像，返回多幅图像的物体位置信息

```c++
namespace Algorithm {
namespace Detect{ 
class LocalMethod {
 public:
  LocalMethod() = default;
  virtual ~LocalMethod() = default;

  virtual void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) = 0;

  virtual void Predict(const cv::Mat &img,std::vector<Object> &pos) = 0;

  virtual void Predict(const cv::Mat &img,std::vector<cv::Rect> &rect,
            std::vector<std::vector<Object>> &pos) = 0;

  virtual void Predict(const std::vector<cv::Mat> &im_mats,
          std::vector<std::vector<Object>> &pos) =0;

};
}  //namespace Detect
}  // namespace Algorithm
```

## EAST文本检测类

在Algorithm的Detect命名空间中定义了EAST 类，该类继承自LocalMethod方法

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

有三类接口可供调用，分别为对应单幅图像和单感兴趣区域，返回该幅图像中文本位置信息；单幅图像和多感兴趣区域，返回该幅图像多感兴趣区域文本位置信息；多幅图像，返回多幅图像的文本位置信息

其中net__为模型对象，用来加载模型，in_data_为输入数据对象，用来作为模型输入，in_shape定义了模型输入形状，in_str和out_str为输入、输出 字段

In_num_为输入图像大小，in_c_为输入图像通道数,in_h_为输入图像高,In_w为输入图像宽

```c++
namespace Algorithm {

namespace Detect {

class EAST: public LocalMethod{
 public:
   void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) override ;

   void Predict(const cv::Mat &im_mat,
             std::vector<Object> &pos) override;

   void Predict(const std::vector<cv::Mat> &im_mats,
                 std::vector<std::vector<Object>> &pos) override ;

   void Predict(const cv::Mat &img,std::vector<cv::Rect> &rois,std::vector<std::vector<Object>> &pos) override;


 private:
  void Process(const std::vector<float> &in_data, const std::vector<int> &in_shape, int offset,
                std::vector<std::vector<Quad>> &quad);

  Shadow::Network net_;
  std::vector<float> in_data_;
  std::vector<int> in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_;
};

}  // namespace Detect

}  // namespace Algorithm
```

## DetectSSD通用物体检测类

在Algorithm的Detect命名空间中定义了DetectSSD 类，该类继承自LocalMethod方法

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

有三类接口可供调用，分别为对应单幅图像和单感兴趣区域，返回该幅图像中通用物体位置信息；单幅图像和多感兴趣区域，返回该幅图像多感兴趣区域通用物体位置信息；多幅图像，返回多幅图像的通用物体位置信息

其中net__为模型对象，用来加载模型，in_data_为输入数据对象，用来作为模型输入，in_shape定义了模型输入形状，in_str和out_str为输入、输出 字段

setConfidencethreshold设置边界框过滤阈值

In_num_为输入图像大小，in_c_为输入图像通道数,in_h_为输入图像高,In_w为输入图像宽,background_label_id为背景标签id，threshold为阈值筛选阈值，nms_threshold为非极大值抑制阈值

```c++
class DetectSSD final : public LocalMethod {
 public:
  DetectSSD() = default;

  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) override;

  void SetConfidenceThreshold(float confidence_threshold);

  void Predict(const std::vector<cv::Mat> &im_mats,std::vector<std::vector<Object>> &pos) override ;
  
  void Predict(const cv::Mat &img,std::vector<Object> &pos) override;
  
  void Predict(const cv::Mat &img,std::vector<cv::Rect> &rect,std::vector<std::vector<Object>> &pos) override;

private:

  void Process(const std::vector<float> &in_data, const std::vector<int> &in_shape,
               std::vector<std::vector<Boxes>> &Gboxes, Profiler *profiler);

  Shadow::Network net_;
  std::vector<float> in_data_;
  std::vector<int> in_shape_;
  std::string in_str_, out_str_;
  int in_num_, in_c_, in_h_, in_w_, background_label_id_;
  float threshold_, nms_threshold_;
};
```

## Detection类

在Algorithm的Detect命名空间中定义了Detection 类，该类是EAST和DetectSSD类的一层封装

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

有三类接口可供调用，分别为对应单幅图像和单感兴趣区域，返回该幅图像中物体位置信息；单幅图像和多感兴趣区域，返回该幅图像多感兴趣区域物体位置信息；多幅图像，返回多幅图像的物体位置信息

setConfidencethreshold设置边界框过滤阈值

其中impl为检测实现对象，通过隐藏封装，用户可以方便的使用我们的检测类

```c++
namespace Algorithm {
    class DetectionImpl;
    class Detection{
    public:
        Detection()=default;
        void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

        void Predict(const std::vector<cv::Mat> &im_mat, std::vector<std::vector<Object>> &pos);
        
        void Predict(const cv::Mat &img, std::vector<Object> &pos);
        
        void Predict(const cv::Mat &img,std::vector<cv::Rect> &rois,std::vector<std::vector<Object>> & pos);

        void SetConfidenceThreshold(float confidence_threshold);

    private:
        DetectionImpl *impl;
    };
}
```

# OCR Common

在Algorithm的OCR命名空间中定义了CRNN 类，该类用于文本检测

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

有三类接口可供调用，分别为对应单幅图像和单感兴趣区域，返回该幅图像中文本信息；单幅图像和多感兴趣区域，返回该幅图像多感兴趣区域文本信息；多幅图像，返回多幅图像的文本信息

其中impl为文本识别实现对象，通过隐藏封装，用户可以方便的使用我们的文本识别类

```c++
namespace Algorithm {

    namespace OCR {
        class CRNNImpl;

        class CRNN{
        public:
            CRNN();

            void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
  
            void Predict(const cv::Mat &img,std::string &contents,std::vector<float> &scores);

            void Predict(const cv::Mat &img,std::vector<cv::Rect> &rois,std::vector<std::string> &contents,std::vector<std::vector<float>> &scores);

            void Predict(const std::vector<cv::Mat> &img,std::vector<std::string> &contents,std::vector<std::vector<float>> &scores);


        private:
            CRNNImpl *impl;
        };
    }
}
```

# 交通信号灯识别类

在TRAFFIC命名空间中定义了TrafficLightRecog 类，该类用于交通信号灯识别，底层通过调用Classify类来实现分类的基本功能

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

Predict函数需要指定图像的区域，返回对应区域的交通信号灯索引

Colors用于将交通信号灯索引转化为对应的信号枚举类型

```c++
namespace TRAFFIC {


    enum TrafficLightColor {
        kColorEmpty = 0,
        kColorGreen = 1,
        kColorRed = 2,
        kColorYellow = 3,
        kColorBlack = 4
    };

    class TrafficLightRecog{
    public:
        //static std::vector<TrafficLightColor> Colors(const std::vector<VecFloat>& scores);
    public:
        TrafficLightRecog()=default;
        static std::vector<TrafficLightColor> Colors(const std::vector<std::vector<float>>& scores);
        void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
        void Predict(const cv::Mat &im_mat, const std::vector<cv::Rect> &boxes,
                     std::vector<std::vector<float>> &scores);

    };
    
    Algorithm::Classify::Classify cls;

}  // namespace TRAFFIC
```

# 号牌识别

## 机动车号牌识别

在Algorithm的Vehicle命名空间中定义了VehiclePlate 类，该类用于机动车号牌识别，该类通过调用Classify、EASD、CRNN三种基本模型来实现机动车的号牌检测

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

SetFirstCharacterDefaultValue设置第一个字符的默认值

Predict用于对于给定的单幅图像进行自动化的机动车号牌识别，返回Object的号牌对象

其中ease_为EAST对象，classify为Classify对象，crnn_single和crnn_double为CRNN对象

```c++
namespace Algorithm {

namespace Vehicle {

class VehiclePlate {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
  void SetFirstCharacterDefaultValue(float min_score, const std::string& default_value) {
    first_character_min_score_      = min_score;
    first_character_default_value_  = default_value;
  }

  void Predict(const cv::Mat &im_mat, std::vector<Object> &pos);

 private:

  const cv::Rect SafeRect(const cv::Mat &src, const cv::RotatedRect &src_rect);
  
  Detect::EAST east_;
  Algorithm::Classify::Classify classify_;
  Algorithm::OCR::CRNN crnn_single_, crnn_double_;
  float first_character_min_score_ = 0.0f;
  std::string first_character_default_value_;
};

}  // namespace Plate

}  // namespace Algorithm
```

## 外卖号牌识别

在Algorithm的Waimai命名空间中定义了WaimaiPlate 类，该类用于机动车号牌识别，该类通过调用EASD、CRNN两种基本模型来实现机动车的号牌检测

使用Setup来加载模型，其中MetaNetParam为模型文件，gpu_id为需要指定的gpu ID；

Predict用于对于给定的单幅图像进行自动化的外卖人员号牌识别，返回Object的号牌对象

其中ease_为EAST对象，crnn_为CRNN对象

```c++
namespace Algorithm {

namespace Waimai {

class WaiMaiPlate {
 public:
  void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);

  void Predict(const cv::Mat &im_mat,std::vector<Object> &pos);

 private:

  Detect::EAST east_;
  OCR::CRNN crnn_;
};

}  // namespace Plate

}  // namespace Algorithm
```