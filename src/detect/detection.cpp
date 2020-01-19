//
// Created by tao hu on 2019/12/25.
//

#include "detection.h"
#include "detect/detectionImpl.hpp"

namespace Algorithm{
    void Detection::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
        impl=new DetectionImpl(meta_net_param,gpu_id);
    }
    void Detection::Predict(const std::vector<cv::Mat> &im_mat, std::vector<std::vector<Object>> &pos) {
        impl->Predict(im_mat,pos);
    }
    void Detection::SetConfidenceThreshold(float confidence_threshold) {
        impl->SetConfidenceThreshold(confidence_threshold);
    }

    void Detection::Predict(const cv::Mat &img, std::vector<Object> &pos) {
        impl->Predict(img,pos);
    }

    void Detection::Predict(const cv::Mat &img, std::vector<cv::Rect> &rois, std::vector<std::vector<Object>> &pos) {
        impl->Predict(img,rois,pos);
    }

}
