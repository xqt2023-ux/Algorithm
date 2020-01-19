#include "common/io.hpp"
#include "detect/detection.h"
#include <iostream>
#include "opencv2/opencv.hpp"

int main(int argc, char const *argv[]) {

    tron::MetaNetParam meta_net_param;
    //face.tronmodel
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/project/testData/car.tronmodel", &meta_net_param);
    auto det=std::make_shared<Algorithm::Detection>();
    //face.jpg
    det->Setup(meta_net_param,0);
    cv::Mat img = cv::imread("/root/my/project/testData/car.jpeg", 1);
    std::vector<cv::Mat> input;
    input.push_back(img);
    std::vector<std::vector<Algorithm::Object>> result;
    det->Predict(input,result);
    cv::rectangle(img,cv::Point(result[0][0].pos[0].x,result[0][0].pos[0].y),cv::Point(result[0][0].pos[2].x,result[0][0].pos[2].y),cv::Scalar(0,0,255));
    cv::imwrite("result.png",img);
    return 0;
}
