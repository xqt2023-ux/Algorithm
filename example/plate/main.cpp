#include"plate/vehicle_plate.hpp"
#include "opencv2/opencv.hpp"
#include "common/io.hpp"
#include "common/boxes.hpp"
#include "string"
int main(int argc, char* argv[]) {
    tron::MetaNetParam meta_net_param;
    Algorithm::IO::ReadProtoFromBinaryFile("/root/my/test/model1.tronmodel", &meta_net_param);
    auto det=std::make_shared<Algorithm::Plate::VehiclePlate>();
    det->Setup(meta_net_param,0);
    Algorithm::VecBoxF boxes;
    auto img=cv::imread("/root/my/test/car.jpeg",1);
    det->Predict(img,&boxes);
    std::cout<<boxes[0].plates[0].content;
    return 0;
}
