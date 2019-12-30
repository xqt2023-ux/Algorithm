//
// Created by tao hu on 2019/12/24.
//

#include "classify.h"
#include "classifyImpl.hpp"

namespace Algorithm {

    namespace OCR {
        void Classify::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
            impl->Setup(meta_net_param, gpu_id);
        }



        Classify::Classify() {
            impl = new ClassifyImpl();
        }

        void Classify::Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::vector<float>> &types) {
            impl->Predict(im_mats, types);
        }


    }
}