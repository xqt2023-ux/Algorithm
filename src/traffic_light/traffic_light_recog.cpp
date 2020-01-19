#include "traffic_light_recog.hpp"

#define MAX_BATCH_SIZE 10

namespace TRAFFIC {

    void TrafficLightRecog::Setup(const tron::MetaNetParam &meta_net_param,
                                   int gpu_id) {
         cls.Setup(meta_net_param,gpu_id);
    }


    void TrafficLightRecog::Predict(const cv::Mat &im_mat, const std::vector<cv::Rect> &boxes,
                                 std::vector<std::vector<float>> &scores) {
        scores.clear();
        cls.Predict(im_mat,boxes,scores);
    }
    //将index转化为灯的颜色
    std::vector<TrafficLightColor> TrafficLightRecog::Colors(const std::vector<std::vector<float>>& scores){
        std::vector<TrafficLightColor> lightstatus;
        for (int i = 0; i < scores.size(); i++){
            auto index = std::max_element(scores[i].begin(),scores[i].end());
            int id = index-scores[i].begin();
            lightstatus.push_back(TrafficLightColor(id+1));
        }
        return std::move(lightstatus);
    }
}  // namespace TRAFFIC
