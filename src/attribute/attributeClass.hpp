#ifndef ATTRIBUTE_HPP
#define ATTRIBUTE_HPP

#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "common/tad_internal.hpp"
#include "common/log.hpp"
#include "common/util.hpp"
#include "common/json.hpp"
#include "core/network.hpp"
#include "common/type.hpp"
#include "proto/tron.pb.h"

using namespace Algorithm;
namespace Algorithm {
namespace Attribute {

struct AttributeInfo {
  int label;
  float score;
};

using AttributeInfos = std::vector<AttributeInfo>;

struct Config {
  int attribute_batch_size = 1;
  int class_index_person = 1;
  int class_index_motor = 2;
  int class_index_non_motor = 3;
};

inline void parse_config(const std::string &config_file, Config *config) {
  if (!config_file.empty()) {
    std::string config_str;
    if (Path(config_file).is_file()) {
      config_str = Util::read_text_from_file(config_file);
    } else {
      config_str = config_file;
    }
    const auto &document = get_document(config_str);

    config->attribute_batch_size =
        get_int(document, "attribute_batch_size", config->attribute_batch_size);
  }
}

class AttributeEngine {
 public:
  AttributeEngine(const tron::MetaNetParam &meta_net_param, int gpu_id,
                  int num_attrs = 1);
  void Predict(VecMat &imges, std::vector<VecRectF> &boxes,
               std::vector<std::vector<AttributeInfo>> &attributes,
               int batch_size = 1);
  void Predict(VecMat &imges, std::vector<VecRectF> &boxes,
               std::vector<std::vector<AttributeInfos>> &attributes,
               int batch_size = 1);
  // void Predict(const cv::Mat &im_mat,std::vector<std::vector<std::pair<int,
  // float>>> *Gattributes);
  //            void ConvertData(const cv::Mat &im_mat, float *data, const RectF
  //            &roi,
  //                             int channel, int height, int width, int flag =
  //                             1, bool transpose = false);
  ~AttributeEngine();

 private:
  void Process(const VecFloat &in_data, const VecInt &in_shape,
               std::vector<std::vector<std::pair<int, float>>> &Battributes,
               std::vector<std::vector<float>> &vehicle_feature);
  void ProcessBatch(float *in_data, std::vector<AttributeInfo> &attributes);

  void ProcessBatch(float *in_data, std::vector<AttributeInfos> &attributes);

  // std::vector<std::pair<int, float>> *Battributes);
  void ConvertData(const cv::Mat &im_mat, float *data, const RectF &roi,
                   int channel, int height, int width);

  Shadow::Network net_;
  VecFloat in_data_;
  VecInt num_classes_, in_shape_;
  int num_class_;
  std::string in_str_, out_str_;
  std::vector<string> out_strs_;
  int in_num_, in_c_, in_h_, in_w_;
  int batch_size_;
};
}  // namespace Attribute
}  // namespace TAD
#endif  // VEHICLE_ATTRIBUTE_ATTRIBUTE_HPP
