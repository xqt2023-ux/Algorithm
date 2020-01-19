//
// Created by 朱日恒 on 2019-02-28.
//

#ifndef TRON_TRAFFICLIGHTRECOG_H
#define TRON_TRAFFICLIGHTRECOG_H


#include <opencv2/opencv.hpp>
#include "classify/classify.h"
#include "algorithm"

namespace TRAFFIC {


    enum TrafficLightColor {
        kColorEmpty = 0,
        kColorGreen = 1,
        kColorRed = 2,
        kColorYellow = 3,
        kColorBlack = 4
    };

    class TrafficLightRecog {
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


#endif //TRON_TRAFFICLIGHTRECOG_H
