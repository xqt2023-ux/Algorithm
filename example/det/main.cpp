#include"det/detect.hpp"
#include "common/io.hpp"
#include "opencv2/opencv.hpp"
#include"common/type.hpp"

int main(int argc, char const *argv[]) {
    auto det=std::make_shared<Algorithm::Detect::DetectModule>();
    tron::MetaNetParam meta_net_param;
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/test/face.tronmodel", &meta_net_param);
    std::string config;
    int code;  
    det->Setup(meta_net_param,config,0,code);  
    cv::Mat img=cv::imread("/root/my/test/face.jpg",1);
    Algorithm::VecMat input;
    input.push_back(std::make_shared<cv::Mat>(img));
    std::vector<std::vector<Det::RectInfo>> boxes;
    det->Process(input,boxes,code);
    cv::rectangle(img,boxes[0][0].rect,cv::Scalar(0,0,255));
    cv::imwrite("result.png",img);
    return 0;
}
