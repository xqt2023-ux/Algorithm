#include "enum.hpp"

#include "common/log.hpp"

namespace Algorithm {

template <>
std::string EnumToStr(const DeviceType& enum_value) {
  switch (enum_value) {
    case DeviceType::kCPU:
      return "CPU";
    case DeviceType::kCUDA:
      return "CUDA";
    default:
      return "";
  }
}

template <>
std::string EnumToStr(const DataLocation& enum_value) {
  switch (enum_value) {
    case DataLocation::kHost:
      return "Host";
    case DataLocation::kDevice:
      return "Device";
    default:
      return "";
  }
}

template <>
DeviceType StrToEnum(const std::string& enum_str) {
  if (enum_str == "CPU") {
    return DeviceType::kCPU;
  } else if (enum_str == "CUDA") {
    return DeviceType::kCUDA;
  } else {
    LOG(FATAL) << "Unsupported device type: " << enum_str;
    return {};
  }
}

template <>
DataLocation StrToEnum(const std::string& enum_str) {
  if (enum_str == "Host") {
    return DataLocation::kHost;
  } else if (enum_str == "Device") {
    return DataLocation::kDevice;
  } else {
    LOG(FATAL) << "Unsupported data location: " << enum_str;
    return {};
  }
}

}  // namespace Algorithm
