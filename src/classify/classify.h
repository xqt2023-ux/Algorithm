//
// Created by tao hu on 2019/12/24.
//
#pragma once
#include "core/network.hpp"
#include "opencv2/opencv.hpp"

namespace Algorithm {

    namespace OCR {
        class ClassifyImpl;

        class Classify {
        public:
            Classify();

            void Setup(const tron::MetaNetParam &meta_net_param, int gpu_id);


            void Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::vector<float>> &types);

        private:

            ClassifyImpl *impl;
        };
    }
}