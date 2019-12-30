#ifndef VEHICLE_ATTRIBUTE_ATTRIBUTE_HPP
#define VEHICLE_ATTRIBUTE_ATTRIBUTE_HPP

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

enum VehicleType {
  Vehicle_Car = 0x0101,
  Vehicle_Pick_up,
  Vehicle_Light_bus,
  Vehicle_Bus,
  Vehicle_Truck,
  Vehicle_Muck_truck,
  Vehicle_Heavy_truck,
  Vehicle_Van_truck,
  Vehicle_Taxi
};

enum VehicleDirectionType {
  Vehicle_Front = 0x0301,
  Vehicle_Rear,
  Vehicle_No_Direction,
};

inline std::string helperGetStringVehicleDirectionType(VehicleDirectionType t) {
  switch (t)
  {
  case Vehicle_Front:
    return "Front";
  case Vehicle_Rear:
    return "Rear";
  case Vehicle_No_Direction:
    return "No_Direction";
  default:
    break;
  }
  char buf[32];
  sprintf(buf, "%d", t);
  return buf;
}

inline bool helperIsLargeVehicle(VehicleType t) {
  switch (t)
  {
  case Vehicle_Car:
    return false;
  case Vehicle_Pick_up:
  case Vehicle_Light_bus:
  case Vehicle_Bus:
  case Vehicle_Truck:
  case Vehicle_Muck_truck:
  case Vehicle_Heavy_truck:
  case Vehicle_Van_truck:
    return true;
  case Vehicle_Taxi:
    return false;
  default:
    return true;
  }
}

inline std::string helperGetStringVehicleType(VehicleType t) {
  switch (t)
  {
  case Vehicle_Car:
    return "Car";
  case Vehicle_Pick_up:
    return "Pick_Up";
  case Vehicle_Light_bus:
    return "Light_Bus";
  case Vehicle_Bus:
    return "Bus";
  case Vehicle_Truck:
    return "Truck";
  case Vehicle_Muck_truck:
    return "Muck_Truck";
  case Vehicle_Heavy_truck:
    return "Heavy_truck";
  case Vehicle_Van_truck:
    return "Van_truck";
  case Vehicle_Taxi:
    return "Taxi";
  default:
    break;
  }
  char buf[32];
  sprintf(buf, "%d", t);
  return buf;
}

class VehicleAttributeModule {
 public:
  VehicleAttributeModule() = default;

  ~VehicleAttributeModule();

 public:
  void Setup(const tron::MetaNetParam &meta_net_param, string &config,
             int gpu_id, int &code);

  void Predict(const cv::Mat &im_mat, VecBoxF *boxes);

  void Predict(const VecMat &vec_mat, vector<VecBoxF> *vec_boxes);

  void Process(VecMat &images, vector<std::vector<Algorithm::RectInfo>> &images_boxes,
               vector<std::vector<AttributeInfos>> &attributes, int &code);

  void Release();

 public:
  Config config_;

 private:
  std::shared_ptr<void> engine_ = nullptr;
};
}  // namespace Attribute
}  // namespace Algorithm

#endif  // ALGORITHM_DETECT_H
