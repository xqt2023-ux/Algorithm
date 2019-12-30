#include "detect.hpp"
#include "common/io.hpp"
#include "common/json.hpp"
#include "common/log.hpp"
#include "common/util.hpp"

#include "document.h"
#include "prettywriter.h"
#include "stringbuffer.h"

#include <opencv2/opencv.hpp>

namespace Algorithm {

namespace Detect {

inline void parse_config(const std::string &config_file, Config *config) {
  if (!config_file.empty()) {
    std::string config_str;
    if (Path(config_file).is_file()) {
      config_str = Util::read_text_from_file(config_file);
    } else {
      config_str = config_file;
    }
    const auto &document = get_document(config_str);

    config->person_vehicle_det_local_model =
        get_string(document, "person_vehicle_det_local_model",
                   config->person_vehicle_det_local_model);
    config->detect_batch_size =
        get_int(document, "detect_batch_size", config->detect_batch_size);
    config->class_index_person =
        get_int(document, "class_index_person", config->class_index_person);
    config->class_index_motor =
        get_int(document, "class_index_motor", config->class_index_motor);
    config->class_index_non_motor = get_int(document, "class_index_non_motor",
                                            config->class_index_non_motor);
    config->tad_type = get_string(document, "tad_type", config->tad_type);
    config->threshold = get_float(document, "detect_threshold", config->threshold);

  }
}

DetectModule::~DetectModule() { LOG(INFO) << "Deconstruct DetectModule"; }

void DetectModule::Setup(const tron::MetaNetParam &meta_net_param,
                         string &config, int gpu_id, int &code) {
  LOG(INFO) << "Setup DetectModule";

  // Parse config params
  parse_config(config, &config_);
  engine_ = std::make_shared<Algorithm::Detection>(meta_net_param, gpu_id);

  auto *engine = reinterpret_cast<Algorithm::Detection *>(engine_.get());
  engine->SetConfidenceThreshold(config_.threshold);
  code = Algorithm::module_status_success;
  LOG(INFO) << "Finished setup DetectModule!";
}

void DetectModule::Release() { LOG(INFO) << "Release DetectModule"; }

inline time_t get_time_stamp() {
  using namespace std::chrono;
  time_point<system_clock, microseconds> tp =
      time_point_cast<microseconds>(system_clock::now());
  auto tmp = duration_cast<microseconds>(tp.time_since_epoch());
  std::time_t timestamp = tmp.count();
  return timestamp;
}

void DetectModule::Process(VecMat &images,
                           vector<std::vector<Algorithm::RectInfo>> &images_boxes,
                           int &code) {
  auto *engine = reinterpret_cast<Algorithm::Detection *>(engine_.get());
  int batch_size = config_.detect_batch_size;
  int num_batch = images.size() / batch_size;
  if (images.size() % batch_size != 0) {
    num_batch++;
  }
  for (int i = 0; i < num_batch; i++) {
    int start_idx = i * batch_size;
    int end_idx = (i + 1) * batch_size;
    if (end_idx > images.size()) {
      end_idx = images.size();
    }
    std::vector<cv::Mat> images_batch;
    std::vector<cv::Rect> rects;
    for (int j = start_idx; j < end_idx; j++) {
      images_batch.push_back(*images[j]);
    }
    vector<vector<Object>> tmp_box;
    engine->Detect(images_batch,&tmp_box);
    for(int j=0;j<tmp_box.size();j++){
        images_boxes.push_back({});
        for(int k=0;k<tmp_box[j].size();k++){
            cv::Rect rect(tmp_box[j][k].position[0].x,tmp_box[j][k].position[0].y,
                    tmp_box[j][k].position[2].x-tmp_box[j][k].position[0].x,
                    tmp_box[j][k].position[2].y-tmp_box[j][k].position[0].y);
            Algorithm::RectInfo temp;
            temp.rect= rect;
            temp.label=tmp_box[j][k].label;
            temp.score=tmp_box[j][k].score;
            images_boxes.back().push_back(temp);
        }
    }
  }

  code = Algorithm::module_status_success;
}

void DetectModule::ProcessROIs(VecMat &images, std::vector<cv::Rect> rois,
                              vector<std::vector<Algorithm::RectInfo>> &images_boxes,
                              int &code) {
    VecMat imgs;
    for(int i=0;i<images.size();i++){
        imgs.push_back(std::make_shared<cv::Mat>((*images[i])(rois[i])));
    }
    this->Process(imgs,images_boxes,code);
}

}  // namespace Detect
}  // namespace Algorithm
