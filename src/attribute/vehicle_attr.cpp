#include "vehicle_attr.hpp"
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
void VehicleAttributeModule::Setup(const tron::MetaNetParam &meta_net_param,
                                   string &config, int gpu_id, int &code) {
  LOG(INFO) << "Create vehicleAttributeModule";
  LOG(INFO) << config;
  // Parse config params
  parse_config(config, &config_);

  engine_ = std::make_shared<AttributeEngine>(meta_net_param, gpu_id, 2);
  code = Algorithm::module_status_success;
  LOG(INFO) << "Finished create vehicleAttributeModule!";
}

void VehicleAttributeModule::Predict(const cv::Mat &im_mat, VecBoxF *boxes) {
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
  vector<vector<Attribute::AttributeInfos>> attributeout;
  Process(im_in, OD_boxes, attributeout, code);

  for (int i = 0; i < attributeout[0].size(); i++) {
    auto &box = boxes->at(i);
    box.attr_type.type = attributeout[0][i][1].label;
    box.attr_type.score = attributeout[0][i][1].score;
    box.attr_direction.type = attributeout[0][i][0].label;
    box.attr_direction.score = attributeout[0][i][0].score;
  }
}

void VehicleAttributeModule::Predict(const VecMat &vec_mat, vector<VecBoxF> *vec_boxes) {
  int code;
  vector<std::vector<Algorithm::RectInfo>> OD_boxes;
  for (auto & boxes : *vec_boxes) {
    std::vector<Algorithm::RectInfo> od_boxes;
    for (int i = 0; i < boxes.size(); i++) {
      Algorithm::RectInfo temprect;
      temprect.rect = cv::Rect{int(boxes.at(i).xmin), int(boxes.at(i).ymin),
                               int(boxes.at(i).xmax - boxes.at(i).xmin + 1),
                               int(boxes.at(i).ymax - boxes.at(i).ymin + 1)};
      temprect.label = boxes.at(i).label;
      temprect.score = boxes.at(i).score;
      od_boxes.push_back(temprect);
    }
    OD_boxes.push_back(od_boxes);
  }

  vector<vector<Attribute::AttributeInfos>> vec_attributeout;
  Process(const_cast<VecMat&>(vec_mat), OD_boxes, vec_attributeout, code);

  for (int i = 0; i < vec_attributeout.size(); i++) {
    auto &boxes = vec_boxes->at(i);
    auto &attributeout = vec_attributeout.at(i);
    for (int j = 0; j < attributeout.size(); ++j) {
      auto &box = boxes.at(j);
      box.attr_type.type = attributeout.at(j)[1].label;
      box.attr_type.score = attributeout.at(j)[1].score;
      box.attr_direction.type = attributeout.at(j)[0].label;
      box.attr_direction.score = attributeout.at(j)[0].score;
    }
  }
}

void VehicleAttributeModule::Process(
    VecMat &images, vector<std::vector<Algorithm::RectInfo>> &OD_boxes,
    vector<std::vector<AttributeInfos>> &attributes, int &code) {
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
        if (attributes[i][j][0].score > 0.7){
          attributes[i][j][0].label += 0x0301;
        }else{
          attributes[i][j][0].label = -1;
        }
        if (attributes[i][j][1].score > 0.7){
          attributes[i][j][1].label += 0x0101;
        }else{
          attributes[i][j][1].label = -1;
        }
    }
  }

  code = Algorithm::module_status_success;
}

void VehicleAttributeModule::Release() {
  LOG(INFO) << "Release VehicleAttributeModule";
}
VehicleAttributeModule::~VehicleAttributeModule() {
  LOG(INFO) << "Deconstruct DetectModule";
}
