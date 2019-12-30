#include "traffic_light_recog.hpp"

#define MAX_BATCH_SIZE 10

using namespace Algorithm;

namespace TRAFFIC {

    std::vector<TrafficLightColor> TrafficLightRecog::Colors(const std::vector<VecFloat>& scores){
        std::vector<TrafficLightColor> lightstatus;
        for (int i = 0; i < scores.size(); i++){
            auto index = Util::top_k(scores[0], 1);
            int id = index[0];
            lightstatus.push_back(TrafficLightColor(id+1));
        }
        return std::move(lightstatus);
    }

    void TrafficLightRecog::Setup(const tron::MetaNetParam &meta_net_param,
                                   int gpu_id) {
        net_.Setup(gpu_id);

        net_.LoadModel(meta_net_param.network(0));
       // net_.LoadTRTModel(meta_net_param.network(0), MAX_BATCH_SIZE);

        const auto &in_blob = net_.in_blob();
        CHECK_EQ(in_blob.size(), 1);
        in_str_ = in_blob[0];

        const auto &out_blob = net_.out_blob();
        CHECK_EQ(out_blob.size(), 1);
        prob_str_ = out_blob[0];

        in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
        CHECK_EQ(in_shape_.size(), 4);

        in_c_ = in_shape_[1];
        in_h_ = in_shape_[2];
        in_w_ = in_shape_[3];
        in_num_ = in_c_ * in_h_ * in_w_;

        num_classes_ = net_.get_single_argument<int>("num_classes", 1000);
        resize_shape_ = net_.get_repeated_argument<int>("resize", {36,36});
    }

    inline void ConvertData(const cv::Mat &im_mat, float *data, const RectF &roi,
                            int channel, int height, int width, int resize_width, int resize_height, int flag = 1,
                            bool transpose = false) {
        CHECK(!im_mat.empty());
        CHECK_NOTNULL(data);

        int c_ = im_mat.channels(), h_ = im_mat.rows, w_ = im_mat.cols;
        int dst_spatial_dim = height * width;

        if (roi.w <= 1 && roi.h <= 1) {
            if (roi.x < 0 || roi.y < 0 || roi.x + roi.w > 1 || roi.y + roi.h > 1) {
                LOG(FATAL) << "Crop region overflow!";
            }
        } else if (roi.w > 1 && roi.h > 1) {
            if (roi.x < 0 || roi.y < 0 || roi.x + roi.w > w_ || roi.y + roi.h > h_) {
                LOG(FATAL) << "Crop region overflow!";
            }
        } else {
            LOG(FATAL) << "Crop scale must be the same!";
        }

        float *data_r = nullptr, *data_g = nullptr, *data_b = nullptr,
                *data_gray = nullptr;
        if (channel == 3 && flag == 0) {
            // Convert to RRRGGGBBB
            data_r = data;
            data_g = data + dst_spatial_dim;
            data_b = data + (dst_spatial_dim << 1);
        } else if (channel == 3 && flag == 1) {
            // Convert to BBBGGGRRR
            data_r = data + (dst_spatial_dim << 1);
            data_g = data + dst_spatial_dim;
            data_b = data;
        } else if (channel == 1) {
            // Convert to Gray
            data_gray = data;
        } else {
            LOG(FATAL) << "Unsupported flag " << flag;
        }

        auto roi_x = static_cast<int>(roi.w <= 1 ? roi.x * w_ : roi.x);
        auto roi_y = static_cast<int>(roi.h <= 1 ? roi.y * h_ : roi.y);
        auto roi_w = static_cast<int>(roi.w <= 1 ? roi.w * w_ : roi.w);
        auto roi_h = static_cast<int>(roi.h <= 1 ? roi.h * h_ : roi.h);

        cv::Rect cv_roi(roi_x, roi_y, roi_w, roi_h);
        cv::Size cv_size(resize_width, resize_height);


        //cv::Size cv_size(width, height);

        cv::Mat im_resize;
        if (roi_x != 0 || roi_y != 0 || roi_w != w_ || roi_h != h_) {
            cv::resize(im_mat(cv_roi), im_resize, cv_size);
        } else {
            cv::resize(im_mat, im_resize, cv_size);
        }

        int crop_square = width;
        cv::Mat im_crop;
        int offsetW = ( cv_size.width - crop_square) / 2;
        int offsetH = ( cv_size.height - crop_square) / 2;
        cv::Rect crop_roi(offsetW, offsetH, crop_square, crop_square);
        im_crop = im_resize(crop_roi).clone();

        int dst_h = height, dst_w = width;
        if (transpose) {
            cv::transpose(im_crop, im_crop);
            dst_h = width, dst_w = height;
        }

        if (channel == 3) {
            CHECK_EQ(c_, 3);
            for (int h = 0; h < dst_h; ++h) {
                const auto *data_src = im_crop.ptr<uchar>(h);
                for (int w = 0; w < dst_w; ++w) {
                    *data_b++ = static_cast<float>(*data_src++);
                    *data_g++ = static_cast<float>(*data_src++);
                    *data_r++ = static_cast<float>(*data_src++);
                }
            }
        } else if (channel == 1) {
            cv::Mat im_gray;
            cv::cvtColor(im_crop, im_gray, cv::COLOR_BGR2GRAY);
            for (int h = 0; h < dst_h; ++h) {
                const auto *data_src = im_gray.ptr<uchar>(h);
                for (int w = 0; w < dst_w; ++w) {
                    *data_gray++ = static_cast<float>(*data_src++);
                }
            }
        } else {
            LOG(FATAL) << "Unsupported flag " << flag;
        }
    }

    void TrafficLightRecog::Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
                                 std::vector<VecFloat> *scores) {
        scores->clear();

        if (boxes.empty()) return;

        int num_boxes = static_cast<int>(boxes.size());

        VecInt batch_sizes;
        int num_batch = num_boxes / MAX_BATCH_SIZE;
        for (int n = 0; n < num_batch; ++n) {
            batch_sizes.push_back(MAX_BATCH_SIZE);
        }
        int left = num_boxes % MAX_BATCH_SIZE;
        if (left != 0) {
            batch_sizes.push_back(left);
        }

        int offset = 0;
        for (auto batch : batch_sizes) {
            in_data_.resize(batch * in_num_, 0);
            in_shape_[0] = batch;
            for (int b = 0; b < batch; ++b) {
                ConvertData(im_mat, in_data_.data() + b * in_num_,
                            boxes[offset + b].RectFloat(), in_c_, in_h_, in_w_,resize_shape_[0],resize_shape_[1]);
            }

            Process(in_data_, in_shape_, scores);

            offset += batch;
        }
    }

    void TrafficLightRecog::Predict(const Algorithm::VecMat &im_mats, const VecBoxF &boxes,
                                 std::vector<VecFloat> *scores) {
        scores->clear();

        if (boxes.empty()) return;

        int num_boxes = static_cast<int>(boxes.size());

        VecInt batch_sizes(num_boxes / MAX_BATCH_SIZE + 1, MAX_BATCH_SIZE);
        batch_sizes.back() = num_boxes % MAX_BATCH_SIZE;

        int offset = 0;
        for (auto batch : batch_sizes) {
            in_data_.resize(batch * in_num_);
            in_shape_[0] = batch;
            for (int b = 0; b < batch; ++b) {
                ConvertData(*im_mats[offset +b], in_data_.data() + b * in_num_,
                            boxes[offset + b].RectFloat(), in_c_, in_h_, in_w_, resize_shape_[0],resize_shape_[1]);
            }

            Process(in_data_, in_shape_, scores);

            offset += batch;
        }
    }

    void TrafficLightRecog::Process(const VecFloat &in_data, const VecInt &in_shape,
                                 std::vector<VecFloat> *scores) {
        std::map<std::string, float *> data_map;
        std::map<std::string, VecInt> shape_map;
        data_map[in_str_] = const_cast<float *>(in_data.data());
        shape_map[in_str_] = in_shape;

        net_.Forward(data_map, shape_map);

        const auto *prob_data = net_.GetBlobDataByName<float>(prob_str_);

        for (int b = 0; b < in_shape[0]; ++b) {
            scores->push_back(VecFloat(prob_data, prob_data + num_classes_));
            prob_data += num_classes_;
        }
    }

}  // namespace TRAFFIC
