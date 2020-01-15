#ifndef ALG_COMMON_TYPE_HPP
#define ALG_COMMON_TYPE_HPP

#if defined(_WIN32)
#define _USE_MATH_DEFINES
#endif

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <list>
#include <string>
#include <vector>
#include <unordered_map>
#include "opencv2/opencv.hpp"

namespace Algorithm {

struct Attr{
    int type=-1;
    float socre=0;
};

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

class Quad{
public:
    cv::Point2f p[4];
};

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

class RectF{

public:
    float x,y,w,h;
    RectF(float x_,float y_,float w_,float h_):x(x_),y(y_),w(w_),h(h_){}
    RectF(const cv::Rect &rect){
        x=rect.x,y=rect.y,w=rect.width,h=rect.height;
    }
};

}  // namespace Algorithm

#endif  // SCOPE_COMMON_TYPE_HPP
