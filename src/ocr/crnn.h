//
// Created by tao hu on 2019/12/25.
//

#ifndef UNTITLED1_CRNN_H
#define UNTITLED1_CRNN_H

#endif //UNTITLED1_CRNN_H

#pragma once
#include "core/network.hpp"
#include "opencv2/opencv.hpp"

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
