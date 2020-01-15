//
// Created by tao hu on 2019/12/24.
//
#include "classify.h"
#include "classifyImpl.hpp"

namespace Algorithm {
namespace Classify{
    Classify::Classify(){
        impl=new ClassifyImpl();
    }
    void Classify::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
        impl->Setup(meta_net_param, gpu_id);
    }

    void Classify::Predict(const cv::Mat &im_mats, std::vector<float> &types) {
        impl->Predict(im_mats, types);
    }
    
    void Classify::Predict(const cv::Mat &im_mats,const std::vector<cv::Rect> &rois,std::vector<std::vector<float>> &types){
        for(auto roi:rois) {
            std::vector<float> type;
            auto img=im_mats(roi);
            impl->Predict(img,type);
            types.push_back(type);
        }
    }
}
}
