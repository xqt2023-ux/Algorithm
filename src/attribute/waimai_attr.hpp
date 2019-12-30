#ifndef WAIMAI_ATTRIBUTE_ATTRIBUTE_HPP
#define WAIMAI_ATTRIBUTE_ATTRIBUTE_HPP

#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "attributeClass.hpp"
#include "detect/detection.h"
#include "common/tad_internal.hpp"

using namespace std;
using namespace Attribute;

namespace Algorithm {

namespace Attribute {

enum WaimaiType {
  WaiMai_MEITUAN = 0x0201,
  WaiMai_ELE,
  WaiMai_OTHER,
  WaiMai_PERSON,
  WaiMai_SHUNFENG,
  WaiMai_JINGDONG,
  WaiMai_SUSPECT,
};

inline std::string helperGetStringWaimaiType(WaimaiType t) {
  switch (t) {
    case WaiMai_MEITUAN:
      return "Meituan";
    case WaiMai_ELE:
      return "Ele";
    case WaiMai_OTHER:
      return "Nonmotor_Other";
    case WaiMai_PERSON:
      return "Person";
    case WaiMai_SHUNFENG:
      return "Shunfeng";
    case WaiMai_JINGDONG:
      return "Jingdong";
    case WaiMai_SUSPECT:
      return "Nomotor_Suspect";
    default:
      break;
  }
  char buf[32];
  sprintf(buf, "%d", t);
  return buf;
}

class WaiMaiAttributeModule {
 public:
  WaiMaiAttributeModule() = default;

  ~WaiMaiAttributeModule();

 public:
  void Setup(const tron::MetaNetParam &meta_net_param, string &config,
             int gpu_id, int &code);

  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

  void Process(VecMat &images, vector<std::vector<Algorithm::RectInfo>> &images_boxes,
               vector<std::vector<AttributeInfo>> &attributes, int &code);

  void Release();

 public:
  Config config_;

 private:
  std::shared_ptr<void> engine_ = nullptr;
};
}  // namespace Attribute
}  // namespace Algorithm

#endif  // ALGORITHM_DETECT_H
