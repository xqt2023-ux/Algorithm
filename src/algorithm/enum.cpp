#include "enum.hpp"

#include "common/log.hpp"

namespace Algorithm {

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
