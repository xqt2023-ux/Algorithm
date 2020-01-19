#include "detect_ssd.hpp"

namespace Algorithm {

void DetectSSD::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  net_.Setup(gpu_id);
  net_.LoadModel(meta_net_param.network(0));

  // net_.LoadTRTModel(meta_net_param.network(0), 12);

  const auto &in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  const auto &out_blob = net_.out_blob();
  CHECK_EQ(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  threshold_ = net_.get_single_argument<float>("threshold", 0.6);
  std::cout << "threshold: " << threshold_ << std::endl;
  background_label_id_ = 0;
  nms_threshold_ = net_.get_single_argument<float>("nms_threshold", 0.3);
}

void DetectSSD::Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::vector<Object>> &pos) {
    int num_im = static_cast<int>(im_mats.size());
    in_shape_[0] = num_im;
    in_data_.resize(num_im * in_num_, 0);
    std::vector<RectF> rois;
    for(const auto & im:im_mats){
        rois.push_back(RectF(0,0,im.size().width,im.size().height));
    }

    for(int b=0;b<im_mats.size();b++){
        Helper::ConvertData(im_mats[b],in_data_.data()+b*in_num_,rois[b],in_c_,in_h_,in_w_);
    }

    Profiler profiler;
    std::vector<std::vector<Boxes>> Gboxes;
    Process(in_data_, in_shape_, Gboxes, &profiler);
    CHECK_EQ(Gboxes.size(), rois.size());
    for (int b = 0; b < Gboxes.size(); ++b) {
        float height = rois[b].h, width = rois[b].w,
                x = rois[b].x, y = rois[b].y;
        pos.push_back({});
        for (auto &box : Gboxes.at(b)) {
            box.x1 =box.x1*width+x;
            box.x2 =box.x2*width+x;
            box.y1 =box.y1*height+y;
            box.y2 =box.y2*height+y;
            Object temp(box);
            pos.back().push_back(temp);
        }
    }

}

void DetectSSD::Process(const std::vector<float> &in_data, const std::vector<int> &in_shape,
                        std::vector<std::vector<Boxes>> &boxes, Profiler *profiler) {
  std::map<std::string, float *> data_map;
  std::map<std::string, std::vector<int>> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  profiler->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler->toc("Forward");

  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);
  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);

  int batch = out_shape[0], num_priors = out_shape[1], num_data = out_shape[2];

  boxes.clear();
  for (int b = 0; b < batch; ++b) {
    std::vector<Boxes> temp;
    for (int n = 0; n < num_priors; ++n, out_data += num_data) {
      int label = static_cast<int>(out_data[0]);
      float score = out_data[1];
      if (label != background_label_id_ && score > threshold_) {
        Boxes box;
        box.x1 = out_data[2];
        box.y1 = out_data[3];
        box.x2 = out_data[4];
        box.y2 = out_data[5];
        box.score = score;
        box.label = label;
        temp.push_back(box);
      }
    }
    boxes.push_back(Boxes::NMS(temp, nms_threshold_));
  }
}

void DetectSSD::SetConfidenceThreshold(float confidence_threshold) {
  threshold_ = confidence_threshold;
}

    void DetectSSD::Predict(const cv::Mat &img, std::vector<Object> &pos) {

    }

    void DetectSSD::Predict(const cv::Mat &img, std::vector<cv::Rect> &rect, std::vector<std::vector<Object>> &pos) {

    }


}  // namespace Algorithm

