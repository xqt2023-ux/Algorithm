//
// Created by tao hu on 2019/12/25.
//
#pragma once
#ifndef UNTITLED1_DETECTION_H
#define UNTITLED1_DETECTION_H

#endif //UNTITLED1_DETECTION_H
#include "core/network.hpp"
#include "opencv2/opencv.hpp"
#include "common/type.hpp"

namespace Algorithm {
    class DetectionImpl;
    class Detection{
    public:
        Detection(const tron::MetaNetParam &meta_net_param, int gpu_id);

        void Detect(const std::vector<cv::Mat> &im_mat, std::vector<std::vector<Algorithm::Object>> *Gpoints);


        void SetConfidenceThreshold(float confidence_threshold);

    private:
        DetectionImpl *impl;
    };
}
