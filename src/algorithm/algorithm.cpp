#include "algorithm.hpp"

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

struct Argument::Impl {
  std::shared_ptr<Shadow::ArgumentHelper> arg_helper_ = nullptr;
};

Argument::Argument() : impl_(std::make_shared<Impl>()) {
  impl_->arg_helper_ = std::make_shared<Shadow::ArgumentHelper>();
}

template <typename T>
Argument::Argument(const T& def) : impl_(std::make_shared<Impl>()) {
  impl_->arg_helper_ = std::make_shared<Shadow::ArgumentHelper>(def);
}

template Argument::Argument(const tron::NetParam&);
template Argument::Argument(const tron::OpParam&);

bool Argument::HasArgument(const std::string& name) const {
  return impl_->arg_helper_->HasArgument(name);
}

#define INSTANTIATE_SINGLE_ARGUMENT(fieldname, T)                         \
  template <>                                                             \
  T Argument::GetSingleArgument<T>(const std::string& name,               \
                                   const T& default_value) const {        \
    return impl_->arg_helper_->GetSingleArgument<T>(name, default_value); \
  }                                                                       \
  template <>                                                             \
  void Argument::AddSingleArgument<T>(const std::string& name,            \
                                      const T& value) {                   \
    return impl_->arg_helper_->AddSingleArgument<T>(name, value);         \
  }

INSTANTIATE_SINGLE_ARGUMENT(s_f, float);
INSTANTIATE_SINGLE_ARGUMENT(s_i, int);
INSTANTIATE_SINGLE_ARGUMENT(s_i, bool);
INSTANTIATE_SINGLE_ARGUMENT(s_s, std::string);
#undef INSTANTIATE_SINGLE_ARGUMENT

#define INSTANTIATE_REPEATED_ARGUMENT(fieldname, T)                         \
  template <>                                                               \
  std::vector<T> Argument::GetRepeatedArgument<T>(                          \
      const std::string& name, const std::vector<T>& default_value) const { \
    return impl_->arg_helper_->GetRepeatedArgument<T>(name, default_value); \
  }                                                                         \
  template <>                                                               \
  void Argument::AddRepeatedArgument<T>(const std::string& name,            \
                                        const std::vector<T>& value) {      \
    return impl_->arg_helper_->AddRepeatedArgument<T>(name, value);         \
  }

INSTANTIATE_REPEATED_ARGUMENT(v_f, float);
INSTANTIATE_REPEATED_ARGUMENT(v_i, int);
INSTANTIATE_REPEATED_ARGUMENT(v_i, bool);
INSTANTIATE_REPEATED_ARGUMENT(v_s, std::string);
#undef INSTANTIATE_REPEATED_ARGUMENT

const Shadow::ArgumentHelper& GetArgumentHelper(
    const std::shared_ptr<Argument::Impl>& impl) {
  return *impl->arg_helper_;
}

}  // namespace Algorithm
