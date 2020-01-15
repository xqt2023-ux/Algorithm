#include"ocr/crnn.h"
#include"common/io.hpp"
#include "string"

int main(int argc, char const *argv[]) {
    auto ocr=std::make_shared<Algorithm::OCR::CRNN>();
    tron::MetaNetParam meta_net_param;
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/project/testData/model1.tronmodel", &meta_net_param);
    tron::MetaNetParam ocr_param;
    //single
    ocr_param.add_network()->CopyFrom(meta_net_param.network(3));
    ocr->Setup(ocr_param,0);
    std::vector<cv::Mat> input;
    auto img=cv::imread("/root/my/project/testData/car3.png",1);
    input.push_back(img);
    std::vector<std::string> contents;
    std::vector<std::vector<float>> scores;
    ocr->Predict(input,contents,scores);
    std::cout<<contents[0];
    return 0;
}
