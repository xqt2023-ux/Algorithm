#ifndef TAD_TAD_INTERNAL_HPP
#define TAD_TAD_INTERNAL_HPP

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <opencv2/opencv.hpp>
#include "common/boxes.hpp"

using namespace std;
using namespace cv;

namespace Algorithm {
    enum ModuleStatus {
        module_status_success = 200,
        module_status_skip = 201,
        module_status_method_nullptr = 550,
        module_status_parse_model_error = 551,
        module_status_infer_error = 552,
    };

    enum StreamStatus {
        STREAM_STATUS_UNKNOW = 0,
        STREAM_STATUS_SUCCESS = 1,
        STREAM_STATUS_FAIL = 255,
    };

    enum ObjectType {
        OBJECT_TYPE_NONE = 0,
        OBJECT_TYPE_PERSON = 1,
        OBJECT_TYPE_VEHICLE = 2,
        OBJECT_TYPE_NONMOTOR = 3,
    };

    typedef shared_ptr<Mat> Mat_Ptr;
    typedef vector<Mat_Ptr> VecMat;

    typedef struct ImageObjectsInfo_ {
        string channel_id;
        Mat_Ptr img_ptr;
        VecBoxF objects;
        int  tlc    =-1;
        bool fake   =false;
        int64_t pts =-1;
    } ImageObjectsInfo;

    typedef vector<ImageObjectsInfo> VecImageObjectsInfo;

}
#endif //TAD_TAD_INTERNAL_HPP
