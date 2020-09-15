#include "algorithm.hpp"

#include "common/json_helper.hpp"
#include "common/log.hpp"

#include "core/helper.hpp"

#include <fstream>

namespace Algorithm {

bool ReadBinaryFile(const std::string& binary_file,
                    std::vector<char>* binary_data) {
  std::ifstream ifs(binary_file, std::ios::binary);
  if (ifs.is_open()) {
    ifs.seekg(0, std::ios::end);
    auto binary_size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    binary_data->resize(binary_size, 0);
    ifs.read(binary_data->data(), binary_size);
    return true;
  } else {
    return false;
  }
}

template <typename T>
cv::Mat PerspectiveAlignment(const cv::Mat& im_mat,
                             const std::vector<Point<T>>& points, int dst_h,
                             int dst_w) {
  CHECK_EQ(points.size(), 4);

  std::vector<cv::Point2f> cv_points;
  for (const auto& point : points) {
    cv_points.emplace_back(point.x, point.y);
  }

  std::vector<cv::Point2f> dst_points{
      {0.f, 0.f},
      {static_cast<float>(dst_w), 0.f},
      {static_cast<float>(dst_w), static_cast<float>(dst_h)},
      {0.f, static_cast<float>(dst_h)}};

  const auto& transform = cv::getPerspectiveTransform(cv_points, dst_points);

  cv::Mat aligned_mat;
  cv::warpPerspective(im_mat, aligned_mat, transform, cv::Size(dst_w, dst_h));

  return aligned_mat;
}

template cv::Mat PerspectiveAlignment(const cv::Mat&, const VecPointF&, int,
                                      int);
template cv::Mat PerspectiveAlignment(const cv::Mat&, const VecPointI&, int,
                                      int);

}  // namespace Algorithm

namespace Algorithm {

struct Argument::Impl : public Shadow::ArgumentHelper {
  using ArgumentHelper::ArgumentHelper;

  DEFINE_JSON_SERIALIZATION(arguments_);
};

Argument::Argument() : impl_(std::make_shared<Impl>()) {}

template <typename T>
Argument::Argument(const T& def) : impl_(std::make_shared<Impl>(def)) {}

template Argument::Argument(const tron::NetParam&);
template Argument::Argument(const tron::OpParam&);

bool Argument::HasArgument(const std::string& name) const {
  return impl_->HasArgument(name);
}

#define INSTANTIATE_GET_ADD_ARGUMENT(T)                                     \
  template <>                                                               \
  T Argument::GetSingleArgument<T>(const std::string& name,                 \
                                   const T& default_value) const {          \
    return impl_->GetSingleArgument<T>(name, default_value);                \
  }                                                                         \
  template <>                                                               \
  std::vector<T> Argument::GetRepeatedArgument<T>(                          \
      const std::string& name, const std::vector<T>& default_value) const { \
    return impl_->GetRepeatedArgument<T>(name, default_value);              \
  }                                                                         \
  template <>                                                               \
  void Argument::AddSingleArgument<T>(const std::string& name,              \
                                      const T& value) {                     \
    return impl_->AddSingleArgument<T>(name, value);                        \
  }                                                                         \
  template <>                                                               \
  void Argument::AddRepeatedArgument<T>(const std::string& name,            \
                                        const std::vector<T>& value) {      \
    return impl_->AddRepeatedArgument<T>(name, value);                      \
  }

INSTANTIATE_GET_ADD_ARGUMENT(float);
INSTANTIATE_GET_ADD_ARGUMENT(int);
INSTANTIATE_GET_ADD_ARGUMENT(bool);
INSTANTIATE_GET_ADD_ARGUMENT(std::string);
#undef INSTANTIATE_GET_ADD_ARGUMENT

std::ostream& operator<<(std::ostream& os, const Argument& argument) {
  os << argument.impl_->json_state();
  return os;
}

const Shadow::ArgumentHelper& GetArgumentHelper(const Argument& argument) {
  return *argument.impl_;
}

}  // namespace Algorithm
