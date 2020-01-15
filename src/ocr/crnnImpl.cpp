#include "crnnImpl.hpp"

#include "common/helper.hpp"
#include "common/log.hpp"

#define MAX_BATCH_SIZE 10

namespace Algorithm {

namespace OCR {

void CRNNImpl::Setup(const tron::MetaNetParam &meta_net_param, int gpu_id) {
  net_.Setup(gpu_id);

  net_.LoadModel(meta_net_param.network(0));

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
  in_data_.resize(in_num_, 0);

  keys_ = net_.get_repeated_argument<std::string>("keys");
}

void CRNNImpl::Predict(const std::vector<cv::Mat> &im_mats, std::vector<std::string> &contents,
                   std::vector<std::vector<float>> &scores) {
  contents.clear(), scores.clear();

  if (im_mats.empty()) return;

  int num_boxes = static_cast<int>(im_mats.size());

  std::vector<int> batch_sizes;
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
    in_shape_[0] = batch;
    in_data_.resize(batch * in_num_);
    for (int b = 0; b < batch; ++b) {
      const auto &im_mat = im_mats[b + offset];
      cv::Mat im_gray;
      cv::cvtColor(im_mat, im_gray, cv::COLOR_BGR2GRAY);
      cv::equalizeHist(im_gray, im_gray);
      Helper::ConvertData(im_gray, in_data_.data() + b * in_num_,
                          RectF(0, 0, im_gray.cols, im_gray.rows), in_c_, in_h_,
                          in_w_);
    }

    Process(in_data_, in_shape_, contents, scores);

    offset += batch;
  }
}

void CRNNImpl::Process(const std::vector<float> &in_data, const std::vector<int> &in_shape,
                   std::vector<std::string> &contents, std::vector<std::vector<float>> &scores) {
  std::map<std::string, float *> data_map;
  std::map<std::string, std::vector<int>> shape_map;
  data_map[in_str_] = const_cast<float *>(in_data.data());
  shape_map[in_str_] = in_shape;

  net_.Forward(data_map, shape_map);

  const auto *out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto &out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], out_c = out_shape[1], num_classes = out_shape[2];

  for (int b = 0; b < batch; ++b) {
    std::vector<int> seq(out_c);
    std::vector<float> seq_score(out_c);
    for (int c = 0; c < out_c; ++c, out_data += num_classes) {
      const float *max_score =
          std::max_element(out_data, out_data + num_classes);
      seq[c] = max_score - out_data;
      seq_score[c] = *max_score;
    }

    std::string characters;
    std::vector<float> seq_scores;
    for (int c = 0; c < out_c; ++c) {
      if (seq[c] != 0 && !(c > 0 and seq[c] == seq[c - 1])) {
        characters.append(keys_[seq[c] - 1]);
        seq_scores.push_back(seq_score[c]);
      }
    }

    contents.emplace_back(characters);
    scores.push_back(seq_scores);
  }
}

    void CRNNImpl::Predict(const cv::Mat &img,std::vector<cv::Rect> &rois, std::vector<std::string> &contents, std::vector<std::vector<float>> &scores) {
        contents.clear(), scores.clear();
        int batch=rois.size();

        for (int b = 0; b < batch; ++b) {
            cv::Mat im_gray;
            cv::cvtColor(img, im_gray, cv::COLOR_BGR2GRAY);
            cv::equalizeHist(im_gray, im_gray);
            Helper::ConvertData(im_gray, in_data_.data() + b * in_num_,
                                RectF(0, 0, im_gray.cols, im_gray.rows), in_c_, in_h_,
                                in_w_);
        }

        Process(in_data_, in_shape_, contents, scores);
    }

    void CRNNImpl::Predict(const cv::Mat &img, std::string &content, std::vector<float> &score) {
        std::vector<cv::Mat> im_mats;
        std::vector<std::string> contents;
        std::vector<std::vector<float>> scores;
        im_mats.push_back(img);
        Predict(im_mats,contents,scores);
        content=contents[0];
        score=scores[0];
    }

}  // namespace OCR

}  // namespace TAD
