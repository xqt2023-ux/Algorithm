#ifndef SRC_ALGORITHM_ENUM_HPP_
#define SRC_ALGORITHM_ENUM_HPP_

#include <string>

namespace Algorithm {

enum class DeviceType { kCPU, kCUDA, kMetaX };

enum class DataLocation { kHost, kDevice };

template <typename T>
std::string EnumToStr(const T& enum_value);

template <typename T>
T StrToEnum(const std::string& enum_str);

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_ENUM_HPP_
