#include "common/io.hpp"
#include "detect/detection.h"
#include <iostream>
#include "opencv2/opencv.hpp"
using namespace Det;

int main(int argc, char const *argv[]) {

    tron::MetaNetParam meta_net_param;
    //face.tronmodel
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/test/car.tronmodel", &meta_net_param);
    auto det=std::make_shared<Det::Detection>(meta_net_param,0);
    //face.jpg
    cv::Mat img = cv::imread("/root/my/test/car.jpeg", 1);
    std::vector<cv::Mat> input;
    input.push_back(img);
    std::vector<std::vector<Algorithm::Object>> result;
    det->Detect(input,&result);
    cv::rectangle(img,cv::Point(result[0][0].position[0].x,result[0][0].position[0].y),cv::Point(result[0][0].position[2].x,result[0][0].position[2].y),cv::Scalar(0,0,255));
    cv::imwrite("result.png",img);
    return 0;
}
