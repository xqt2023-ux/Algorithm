#include "waimai_attr.hpp"
#include "attributeClass.hpp"
#include "common/json.hpp"
#include "common/log.hpp"
#include "common/util.hpp"
#include "document.h"
#include "common/type.hpp"

#define MAX_BATCH_SIZE 1
using namespace Algorithm;
using namespace Attribute;

static RectF cvrect2RectF(cv::Rect rect) {
  return RectF(rect.x, rect.y, rect.width, rect.height);
}

// void AttributeClass::Setup(const tron::MetaNetParam &meta_net_param, int
// gpu_id) {
void WaiMaiAttributeModule::Setup(const tron::MetaNetParam &meta_net_param,
                                  string &config, int gpu_id, int &code) {
  LOG(INFO) << "Create vehicleAttributeModule";
  LOG(INFO) << config;
  // Parse config params
  parse_config(config, &config_);

  engine_ = std::make_shared<AttributeEngine>(meta_net_param, gpu_id);
  code = Algorithm::module_status_success;
  LOG(INFO) << "Finished create vehicleAttributeModule!";
}

void WaiMaiAttributeModule::Predict(const cv::Mat &im_mat, VecBoxF *boxes) {
  int code;
  std::vector<Algorithm::RectInfo> od_boxes;
  for (int i = 0; i < boxes->size(); i++) {
      Algorithm::RectInfo temprect;
    temprect.rect = cv::Rect{int(boxes->at(i).xmin), int(boxes->at(i).ymin),
                             int(boxes->at(i).xmax - boxes->at(i).xmin + 1),
                             int(boxes->at(i).ymax - boxes->at(i).ymin + 1)};
    temprect.label = boxes->at(i).label;
    temprect.score = boxes->at(i).score;
    od_boxes.push_back(temprect);
  }

  vector<std::vector<Algorithm::RectInfo>> OD_boxes;
  OD_boxes.push_back(od_boxes);

  VecMat im_in;
  im_in.push_back(std::make_shared<cv::Mat>(im_mat));
  vector<vector<Attribute::AttributeInfo>> attributeout;
  Process(im_in, OD_boxes, attributeout, code);

  for (int i = 0; i < attributeout[0].size(); i++) {
    boxes->at(i).attr_type.type = attributeout[0][i].label;
    boxes->at(i).attr_type.score = attributeout[0][i].score;
  }
}

void WaiMaiAttributeModule::Process(
    VecMat &images, vector<std::vector<Algorithm::RectInfo>> &OD_boxes,
    vector<std::vector<AttributeInfo>> &attributes, int &code) {
  attributes.clear();
  auto *engine = reinterpret_cast<AttributeEngine *>(engine_.get());
  std::vector<VecRectF> roi_boxes;
  for (int i = 0; i < OD_boxes.size(); i++) {
    VecRectF temp;
    for (int j = 0; j < OD_boxes[i].size(); j++) {
      temp.push_back(cvrect2RectF(OD_boxes[i][j].rect));
    }
    roi_boxes.push_back(temp);
  }
  engine->Predict(images, roi_boxes, attributes, config_.attribute_batch_size);

  for (int i = 0; i < attributes.size(); i++) {
    for (int j = 0; j < attributes[i].size(); j++) {
      attributes[i][j].label += WaiMai_MEITUAN;
    }
  }

  code = Algorithm::module_status_success;
}

void WaiMaiAttributeModule::Release() {
  LOG(INFO) << "Release WaiMaiAttributeModule";
}
WaiMaiAttributeModule::~WaiMaiAttributeModule() {
  LOG(INFO) << "Deconstruct WaiMaiAttr";
}
