//
// Created by tao hu on 2019/12/23.
//
#include "classify/classify.h"
#include "common/io.hpp"
#include <iostream>
#include "opencv2/opencv.hpp"

int main(int argc, char const *argv[]) {

    tron::MetaNetParam meta_net_param;
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/test/model.tronmodel", &meta_net_param);
    auto classify=std::make_shared<Algorithm::OCR::Classify>();
    tron::MetaNetParam classify_param;
    classify_param.add_network()->CopyFrom(meta_net_param.network(2));
    classify->Setup(classify_param,0);
    std::vector<std::vector<float>> out;
    std::vector<cv::Mat> input;
    cv::Mat img = cv::imread("/root/my/test/double.jpeg", 1);
    input.push_back(img);
    classify->Predict(input,out);
    /*for(int i=0;i<out.size();i++){
        for(int j=0;j<out[i].size();j++){
            std::cout<<out[i][j]<<" ";
        }
        std::cout<<std::endl;
    }*/
    //1 20727
    std::cout<<out.size()<<" "<<out[0].size()<<std::endl;	
    return 0;
}
