#include "crnn.hpp"

namespace Algorithm {

OCRCRNN::OCRCRNN(const tron::MetaNetParam& meta_net_param,
                 const Shadow::ArgumentHelper& arguments)
    : IOCRMethod(arguments) {
  net_.LoadXModel(meta_net_param.network(0), arguments);

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  const auto& out_blob = net_.out_blob();
  CHECK_GE(out_blob.size(), 1);
  out_str_ = out_blob[0];

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  do_equalize_hist_ = net_.get_single_argument<bool>("do_equalize_hist", false);

  keys_ = net_.get_repeated_argument<std::string>("keys");

  pipeline_ = std::make_shared<CommonPipeLine>(in_c_, in_h_, in_w_);

  pipeline_->CreateThreadPool(
      arguments.GetSingleArgument<int>("max_pipeline_thread", 0));
}

void OCRCRNN::Predict(const std::vector<cv::Mat>& im_mats,
                      std::vector<OCRObject>* objects) {
  objects->clear();

  const auto& batch_sizes =
      Helper::SplitBatch(static_cast<int>(im_mats.size()), max_batch_size_);

  int count = 0;
  for (auto batch : batch_sizes) {
    in_data_.resize(batch * in_num_);
    for (int b = 0; b < batch; ++b) {
      const auto& im_mat = im_mats[count++];
      cv::Mat im_gray;
      cv::cvtColor(im_mat, im_gray, cv::COLOR_BGR2GRAY);

      if (do_equalize_hist_) {
        cv::equalizeHist(im_gray, im_gray);
      }

      std::vector<const void*> inputs = {&im_gray};
      std::vector<void*> outputs = {in_data_.data() + b * in_num_};
      if (pipeline_->CanRunAsync()) {
        pipeline_->RunAsync(inputs, outputs);
      } else {
        pipeline_->Run(inputs, outputs, profiler_);
      }
    }
    pipeline_->Sync();

    in_shape_[0] = batch;

    Process({{in_str_, in_data_.data()}}, {{in_str_, in_shape_}}, objects);
  }
}

void OCRCRNN::Process(const std::map<std::string, void*>& data_map,
                      const std::map<std::string, VecInt>& shape_map,
                      std::vector<OCRObject>* objects) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  const auto* out_data = net_.GetBlobDataByName<float>(out_str_);
  const auto& out_shape = net_.GetBlobShapeByName<float>(out_str_);

  int batch = out_shape[0], out_c = out_shape[1], num_classes = out_shape[2];

  for (int b = 0; b < batch; ++b) {
    VecInt seq(out_c);
    VecFloat seq_score(out_c);
    for (int c = 0; c < out_c; ++c, out_data += num_classes) {
      const float* max_score =
          std::max_element(out_data, out_data + num_classes);
      seq[c] = max_score - out_data;
      seq_score[c] = *max_score;
    }

    OCRObject object{};
    for (int c = 0; c < out_c; ++c) {
      if (seq[c] != 0 && !(c > 0 and seq[c] == seq[c - 1])) {
        object.content.append(keys_[seq[c] - 1]);
        object.scores.push_back(seq_score[c]);
      }
    }

    objects->push_back(std::move(object));
  }
}

REGISTER_OCR_METHOD(crnn, OCRCRNN);

}  // namespace Algorithm
