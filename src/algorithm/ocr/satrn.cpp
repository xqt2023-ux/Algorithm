#include "satrn.hpp"

namespace Algorithm {

OCRSATRN::OCRSATRN(const tron::MetaNetParam& meta_net_param,
                   const Argument& argument)
    : IOCRMethod(argument) {
  net_.LoadXModel(meta_net_param.network(0), GetArgumentHelper(argument));

  const auto& in_blob = net_.in_blob();
  CHECK_EQ(in_blob.size(), 1);
  in_str_ = in_blob[0];

  if (net_.has_argument("out_blob")) {
    out_str_ = net_.get_repeated_argument<std::string>("out_blob");
  } else {
    out_str_ = net_.out_blob();
  }
  CHECK_GE(out_str_.size(), 1);

  in_shape_ = net_.GetBlobShapeByName<float>(in_str_);
  CHECK_EQ(in_shape_.size(), 4);

  in_c_ = in_shape_[1];
  in_h_ = in_shape_[2];
  in_w_ = in_shape_[3];
  in_num_ = in_c_ * in_h_ * in_w_;

  do_equalize_hist_ = net_.get_single_argument<bool>("do_equalize_hist", false);
  padding_ = net_.get_single_argument<bool>("padding", false);
  categories_ = argument.GetRepeatedArgument<std::string>("categories");
  CHECK_EQ(out_str_.size(), categories_.size() + 1);

  keys_ = net_.get_repeated_argument<std::string>("keys");

  Argument pipeline_argument;
  pipeline_argument.AddRepeatedArgument<int>("in_shape", in_shape_);
  SetOpenCVPipeLine(CreatePipeLine("OpenCVResizePipeLine", pipeline_argument));
#if defined(USE_SMCV)
  SetSMCVPipeLine(CreatePipeLine("SMCVResizePipeLine", pipeline_argument));
#endif
}

void OCRSATRN::Predict(const std::vector<cv::Mat>& im_mats,
                       std::vector<OCRObject>* Gobjects) {
  auto in_data = AllocateData<float>(im_mats.size() * in_num_);

  for (int n = 0; n < im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          if (in_c_ == 1) {
            cv::Mat im_gray;
            cv::cvtColor(im_mat, im_gray, cv::COLOR_BGR2GRAY);
            if (do_equalize_hist_) {
              cv::equalizeHist(im_gray, im_gray);
            }
            ocv_pipeline_->Run({&im_gray}, {&im_dst});
          } else {
            ocv_pipeline_->Run({&im_mat}, {&im_dst});
          }
          RunOpenCVConvert({&im_dst}, {data});
        },
        im_mats[n], static_cast<float*>(in_data.get()) + n * in_num_);
  }

  int count = 0;
  while (count < im_mats.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<OCRObject> Bobjects;
    Process({{in_str_, static_cast<float*>(in_data.get()) + count * in_num_}},
            {{in_str_, in_shape_}}, &Bobjects);
    Gobjects->insert(Gobjects->end(), Bobjects.begin(), Bobjects.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());
}

#if defined(USE_SMCV)
void OCRSATRN::Predict(const std::vector<sm_image>& im_srcs,
                       std::vector<OCRObject>* Gobjects) {
  auto in_data = AllocateData<float>(im_srcs.size() * in_num_);

  for (int n = 0; n < im_srcs.size(); ++n) {
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          CHECK_NOTNULL(smcv_pipeline_);
          smcv_pipeline_->Run({&im_src}, {data});
        },
        im_srcs[n], static_cast<float*>(in_data.get()) + n * in_num_);
  }

  int count = 0;
  while (count < im_srcs.size()) {
    in_shape_[0] = worker_->sync(max_batch_size_);
    std::vector<OCRObject> Bobjects;
    Process({{in_str_, static_cast<float*>(in_data.get()) + count * in_num_}},
            {{in_str_, in_shape_}}, &Bobjects);
    Gobjects->insert(Gobjects->end(), Bobjects.begin(), Bobjects.end());
    count += in_shape_[0];
  }

  CHECK(worker_->empty());
}
#endif

void OCRSATRN::Process(const std::map<std::string, void*>& data_map,
                       const std::map<std::string, VecInt>& shape_map,
                       std::vector<OCRObject>* Bobjects) {
  INJECT_PROFILER("Process", profiler_);

  profiler_->tic("Forward");
  net_.Forward(data_map, shape_map);
  profiler_->toc("Forward");

  std::vector<const float*> out_data;
  std::vector<VecInt> out_shape;
  for (const auto& out_str : out_str_) {
    out_data.push_back(net_.GetBlobDataByName<float>(out_str));
    out_shape.push_back(net_.GetBlobShapeByName<float>(out_str));
  }

  Bobjects->resize(in_shape_[0]);

  auto func = [&](int b) {
    auto& object = Bobjects->at(b);

    int out_c = out_shape[0][1], num_classes = out_shape[0][2];

    CHECK_GE(keys_.size(), padding_ ? num_classes - 2 : num_classes - 1);
    VecInt seq(out_c);
    VecFloat seq_score(out_c);
    const auto* out_data_ptr = out_data[0] + b * out_c * num_classes;
    for (int c = 0; c < out_c; ++c, out_data_ptr += num_classes) {
      const float* max_score =
          std::max_element(out_data_ptr, out_data_ptr + num_classes);
      seq[c] = static_cast<int>(std::distance(out_data_ptr, max_score));
      seq_score[c] = *max_score;
    }

    for (int c = 0; c < out_c; ++c) {
      if (seq[c] == num_classes - 1 && !padding_) break;
      if (seq[c] == num_classes - 1 && padding_) continue;
      if (seq[c] == num_classes - 2 && padding_) break;
      object.content.append(keys_[seq[c]]);
      object.scores.push_back(seq_score[c]);
    }

    for (int n = 1; n < out_data.size(); ++n) {
      const auto& shape = out_shape[n];
      CHECK_GE(shape.size(), 2);
      CHECK_EQ(shape[0], in_shape_[0]);
      int out_num = std::accumulate(shape.begin() + 1, shape.end(), 1,
                                    std::multiplies<int>());
      const auto* fea_ptr = out_data[n] + b * out_num;
      object.values.insert(
          {categories_[n - 1], VecFloat(fea_ptr, fea_ptr + out_num)});
    }
  };

  parallel_->Run(0, in_shape_[0], 1, func);
}

iexchange_sp OCRSATRN::PreProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  auto in_data = AllocateData<float>(exchange->batch_size * in_num_);

  for (int n = 0; n < exchange->im_mats.size(); ++n) {
    worker_->enqueue(
        [this](const cv::Mat& im_mat, void* data) {
          cv::Mat im_dst;
          if (in_c_ == 1) {
            cv::Mat im_gray;
            cv::cvtColor(im_mat, im_gray, cv::COLOR_BGR2GRAY);
            if (do_equalize_hist_) {
              cv::equalizeHist(im_gray, im_gray);
            }
            ocv_pipeline_->Run({&im_gray}, {&im_dst});
          } else {
            ocv_pipeline_->Run({&im_mat}, {&im_dst});
          }
          RunOpenCVConvert({&im_dst}, {data});
        },
        *exchange->im_mats[n],
        static_cast<float*>(in_data.get()) + n * in_num_);
  }

#if defined(USE_SMCV)
  for (int n = 0; n < exchange->im_srcs.size(); ++n) {
    worker_->enqueue(
        [this](const sm_image& im_src, void* data) {
          smcv_pipeline_->Run({&im_src}, {data});
        },
        *exchange->im_srcs[n],
        static_cast<float*>(in_data.get()) + n * in_num_);
  }
#endif

  CHECK_EQ(exchange->batch_size, worker_->sync(max_batch_size_));
  CHECK(worker_->empty());

  in_shape_[0] = exchange->batch_size;

  exchange->in_data_map = {{in_str_, in_data}};
  exchange->in_shape_map = {{in_str_, in_shape_}};

  return exchange;
}

iexchange_sp OCRSATRN::ForwardProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  net_.Forward(exchange->in_data_map, exchange->in_shape_map);

  for (const auto& out_str : out_str_) {
    const auto& shape = net_.GetBlobShapeByName<float>(out_str);
    auto count =
        std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
    auto data = net_.GetBlobDataByName<float>(out_str);
    exchange->out_data_map.insert({out_str, VecFloat(data, data + count)});
    exchange->out_shape_map.insert({out_str, shape});
  }

  return exchange;
}

iexchange_sp OCRSATRN::PostProcess(const iexchange_sp& exchange) {
  CHECK_NOTNULL(exchange);

  std::vector<const float*> out_data;
  std::vector<VecInt> out_shape;
  for (const auto& out_str : out_str_) {
    out_data.push_back(exchange->out_data_map[out_str].data());
    out_shape.push_back(exchange->out_shape_map[out_str]);
  }

  auto callback_exchange =
      std::dynamic_pointer_cast<CallbackExchange>(exchange);
  CHECK_NOTNULL(callback_exchange);

  auto ocr_exchange = std::make_shared<OCRExchange>(callback_exchange);

  ocr_exchange->results.resize(ocr_exchange->batch_size);

  auto func = [&](int b) {
    auto& object = ocr_exchange->results[b];

    int out_c = out_shape[0][1], num_classes = out_shape[0][2];

    CHECK_GE(keys_.size(), padding_ ? num_classes - 2 : num_classes - 1);
    VecInt seq(out_c);
    VecFloat seq_score(out_c);
    const auto* out_data_ptr = out_data[0] + b * out_c * num_classes;
    for (int c = 0; c < out_c; ++c, out_data_ptr += num_classes) {
      const float* max_score =
          std::max_element(out_data_ptr, out_data_ptr + num_classes);
      seq[c] = static_cast<int>(std::distance(out_data_ptr, max_score));
      seq_score[c] = *max_score;
    }

    for (int c = 0; c < out_c; ++c) {
      if (seq[c] == num_classes - 1 && !padding_) break;
      if (seq[c] == num_classes - 1 && padding_) continue;
      if (seq[c] == num_classes - 2 && padding_) break;
      object.content.append(keys_[seq[c]]);
      object.scores.push_back(seq_score[c]);
    }

    for (int n = 1; n < out_data.size(); ++n) {
      const auto& shape = out_shape[n];
      CHECK_GE(shape.size(), 2);
      CHECK_EQ(shape[0], ocr_exchange->batch_size);
      int out_num = std::accumulate(shape.begin() + 1, shape.end(), 1,
                                    std::multiplies<int>());
      const auto* fea_ptr = out_data[n] + b * out_num;
      object.values.insert(
          {categories_[n - 1], VecFloat(fea_ptr, fea_ptr + out_num)});
    }
  };

  parallel_->Run(0, ocr_exchange->batch_size, 1, func);

  return ocr_exchange;
}

REGISTER_OCR_METHOD(satrn, OCRSATRN);

}  // namespace Algorithm
