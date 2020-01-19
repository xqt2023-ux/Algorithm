//
// Created by tao hu on 2019/12/23.
//
#include "classify/classify.h"
#include "common/io.hpp"
#include <iostream>
#include "opencv2/opencv.hpp"

int main(int argc, char const *argv[]) {

    tron::MetaNetParam meta_net_param;
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/project/testData/model.tronmodel", &meta_net_param);
    auto classify=std::make_shared<Algorithm::Classify::Classify>();
    tron::MetaNetParam classify_param;
    classify_param.add_network()->CopyFrom(meta_net_param.network(2));
    classify->Setup(classify_param,0);
    std::vector<std::vector<float>> out;
    std::vector<cv::Mat> input;
    cv::Mat img = cv::imread("/root/my/project/testData/double.jpeg", 1);
    input.push_back(img);
    classify->Predict(input,out);
    std::cout<<out.size()<<" "<<out[0].size()<<std::endl;
    std::cout<<out[0][0]<<" "<<out[0][1]<<std::endl;	
    return 0;
}
