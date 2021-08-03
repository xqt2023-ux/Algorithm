#include "module.hpp"

namespace Algorithm {

INSTANTIATE_MODULE(OCRModule);

DEFINE_OCR_MODULE_RUN_FUNCTION(const cv::Mat& im_mat, const VecBoxF& boxes,
                               VecString& Gcontents,
                               std::vector<VecFloat>& Gscores) {
  std::vector<cv::Mat> im_mats;
  for (const auto& box : boxes) {
    const auto& rect = box.rect<int>();
    im_mats.emplace_back(im_mat, cv::Rect(rect.x, rect.y, rect.w, rect.h));
  }

  std::vector<OCRObject> objects;
  method_->Predict(im_mats, &objects);

  Gcontents.clear(), Gscores.clear();
  for (auto& object : objects) {
    Gcontents.push_back(std::move(object.content));
    Gscores.push_back(std::move(object.scores));
  }
}

DEFINE_OCR_MODULE_RUN_FUNCTION(const std::vector<cv::Mat>& im_mats,
                               VecString& Gcontents,
                               std::vector<VecFloat>& Gscores) {
  std::vector<OCRObject> objects;
  method_->Predict(im_mats, &objects);

  Gcontents.clear(), Gscores.clear();
  for (auto& object : objects) {
    Gcontents.push_back(std::move(object.content));
    Gscores.push_back(std::move(object.scores));
  }
}

#if defined(USE_SMCV)
DEFINE_OCR_MODULE_RUN_FUNCTION(const sm_image& im_src, const VecBoxF& boxes,
                               VecString& Gcontents,
                               std::vector<VecFloat>& Gscores) {
  std::vector<sm_image> im_srcs;
  for (const auto& box : boxes) {
    im_srcs.push_back(shallow_crop_sm_image(im_src, box.rect<int>()));
  }

  std::vector<OCRObject> objects;
  method_->Predict(im_srcs, &objects);

  Gcontents.clear(), Gscores.clear();
  for (auto& object : objects) {
    Gcontents.push_back(std::move(object.content));
    Gscores.push_back(std::move(object.scores));
  }
}

DEFINE_OCR_MODULE_RUN_FUNCTION(const std::vector<sm_image>& im_srcs,
                               VecString& Gcontents,
                               std::vector<VecFloat>& Gscores) {
  std::vector<OCRObject> objects;
  method_->Predict(im_srcs, &objects);

  Gcontents.clear(), Gscores.clear();
  for (auto& object : objects) {
    Gcontents.push_back(std::move(object.content));
    Gscores.push_back(std::move(object.scores));
  }
}
#endif

}  // namespace Algorithm
