//
// Created by tao hu on 2019/12/24.
//
#include "core/network.hpp"
#include "opencv2/opencv.hpp"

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

