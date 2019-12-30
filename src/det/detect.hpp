#ifndef ALGORITHM_DETECT_H
#define ALGORITHM_DETECT_H

#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "common/tad_internal.hpp"
#include "detect/detection.h"
#include "common/type.hpp"

using namespace std;
namespace Algorithm {
namespace Detect {

struct Config {
  std::string person_vehicle_det_local_model{""};
  std::string tad_type{""};
  float threshold = 0.8;
  int detect_batch_size = 1;
  int class_index_person = 1;
  int class_index_motor = 2;
  int class_index_non_motor = 3;
};

class DetectModule {
 public:
  DetectModule() = default;

  ~DetectModule();

 public:
  //根据meata_net_param模型属性选择对应算法
  void Setup(const tron::MetaNetParam &meta_net_param, string &config,
             int gpu_id, int &code);

  //传入图像列表，通过images_boxes返回object所在区域
  void Process(VecMat &images, vector<std::vector<Algorithm::RectInfo>> &images_boxes,
               int &code);
  //传入图像和rois，通过images_boxes返回object所在区域
 void ProcessROIs(VecMat &images, std::vector<cv::Rect> rois,
                              vector<std::vector<Algorithm::RectInfo>> &images_boxes,
                              int &code);

  void Release();

 public:
  Config config_;

 private:
  std::shared_ptr<void> engine_ = nullptr;
};
}  // namespace Detect

}  // namespace TAD

#endif  // ALGORITHM_DETECT_H
