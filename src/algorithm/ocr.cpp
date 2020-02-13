#include "algorithm.hpp"

#include "ocr/crnn.hpp"

#include "common/log.hpp"

namespace Algorithm {

OCR::OCR(const tron::MetaNetParam &meta_net_param, const Argument &arguments) {
  const auto &method = meta_net_param.model_info().method();
  if (method == "crnn") {
    method_ = std::make_shared<OCRCRNN>();
  } else {
    LOG(FATAL) << "Unknown method " << method;
  }
  method_->Setup(meta_net_param,
                 Shadow::ArgumentHelper(arguments.GetArguments()));
}

void OCR::Predict(const cv::Mat &im_mat, const VecBoxF &boxes,
                  VecString *Gcontents, std::vector<VecFloat> *Gscores) {
  std::vector<cv::Mat> im_mats;
  for (const auto &box : boxes) {
    const auto &rect = box.RectInt();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  std::vector<OCRObject> objects;
  method_->Predict(im_mats, &objects);

  Gcontents->clear(), Gscores->clear();
  for (const auto &object : objects) {
    Gcontents->push_back(object.content);
    Gscores->push_back(object.scores);
  }
}

void OCR::Predict(const std::vector<cv::Mat> &im_mats, VecString *Gcontents,
                  std::vector<VecFloat> *Gscores) {
  std::vector<OCRObject> objects;
  method_->Predict(im_mats, &objects);

  Gcontents->clear(), Gscores->clear();
  for (const auto &object : objects) {
    Gcontents->push_back(object.content);
    Gscores->push_back(object.scores);
  }
}

}  // namespace Algorithm
