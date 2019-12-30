//
// Created by tao hu on 2019/12/25.
//

#include "crnn.h"
#include "crnnImpl.hpp"

namespace Algorithm {

    namespace OCR {
        CRNN::CRNN() {
            impl=new CRNNImpl();
        }

        void CRNN::Setup(const tron::MetaNetParam & meta_net_param, int gpu_id) {
            impl->Setup(meta_net_param,gpu_id);
        }

        void CRNN::Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::string> *contents,
                           std::vector<std::vector<float >> *scores) {
            impl->Predict(im_mats,contents,scores);
        }

    }
}