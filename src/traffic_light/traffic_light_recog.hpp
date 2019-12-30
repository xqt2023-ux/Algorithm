//
// Created by 朱日恒 on 2019-02-28.
//

#ifndef TRON_TRAFFICLIGHTRECOG_H
#define TRON_TRAFFICLIGHTRECOG_H

#include "common/type.hpp"

#include "common/boxes.hpp"
#include "common/log.hpp"
#include "common/util.hpp"

#include "core/network.hpp"
#include "proto/tron.pb.h"

#include "common/tad_internal.hpp"

#include <opencv2/opencv.hpp>

namespace TRAFFIC {

    typedef std::vector<float> VecFloat;
    typedef std::vector<int> VecInt;

    enum TrafficLightColor {
        kColorEmpty = 0,
        kColorGreen = 1,
        kColorRed = 2,
        kColorYellow = 3,
        kColorBlack = 4
    };

    class TrafficLightRecog {
    public:
        static std::vector<TrafficLightColor> Colors(const std::vector<VecFloat>& scores);
    public:
        TrafficLightRecog()=default;
        void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);
        void Predict(const cv::Mat &im_mat, const Algorithm::VecBoxF &boxes,
                     std::vector<VecFloat> *scores);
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

}  // namespace TRAFFIC


#endif //TRON_TRAFFICLIGHTRECOG_H
