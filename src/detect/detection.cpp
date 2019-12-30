//
// Created by tao hu on 2019/12/25.
//

#include "detection.h"
#include "detect/detectionImpl.hpp"

namespace Algorithm{
    Detection::Detection(const tron::MetaNetParam &meta_net_param, int gpu_id) {
        impl=new DetectionImpl(meta_net_param,gpu_id);
    }
    void Detection::Detect(const std::vector<cv::Mat> &im_mat, std::vector<std::vector<Algorithm::Object>> *Gpoints) {
        impl->Detect(im_mat,Gpoints);
    }
    void Detection::SetConfidenceThreshold(float confidence_threshold) {
        impl->SetConfidenceThreshold(confidence_threshold);
    }

}
