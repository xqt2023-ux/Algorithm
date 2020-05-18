#include "algorithm.hpp"

#include "common/io.hpp"
#include "common/log.hpp"

namespace Algorithm {

bool ReadProtoFromBinaryFile(const std::string& proto_file,
                             google::protobuf::Message* proto) {
  return IO::ReadProtoFromBinaryFile(proto_file, proto);
}

bool ReadProtoFromArray(const void* proto_data, int proto_size,
                        google::protobuf::Message* proto) {
  return IO::ReadProtoFromArray(proto_data, proto_size, proto);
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

  std::vector<cv::Point2f> dst_points{{0.f, 0.f},
                                      {float(dst_w), 0.f},
                                      {float(dst_w), float(dst_h)},
                                      {0.f, float(dst_h)}};

  const auto& transform = cv::getPerspectiveTransform(cv_points, dst_points);

  cv::Mat aligned_mat;
  cv::warpPerspective(im_mat, aligned_mat, transform, cv::Size(dst_w, dst_h));

  return std::move(aligned_mat);
}

template cv::Mat PerspectiveAlignment(const cv::Mat&, const VecPointF&, int,
                                      int);
template cv::Mat PerspectiveAlignment(const cv::Mat&, const VecPointI&, int,
                                      int);

}  // namespace Algorithm

namespace Algorithm {

template <typename T>
Argument::Argument(const T& def) {
  for (const auto& arg : def.arg()) {
    CHECK(!HasArgument(arg.name()))
        << "Duplicated argument name: " << arg.name()
        << " found in def: " << def.name();
    arguments_[arg.name()] = arg;
  }
}

template Argument::Argument(const tron::NetParam&);
template Argument::Argument(const tron::OpParam&);

bool Argument::HasArgument(const std::string& name) const {
  return arguments_.count(name) > 0;
}

#define INSTANTIATE_SINGLE_ARGUMENT(fieldname, T)                      \
  template <>                                                          \
  T Argument::GetSingleArgument<T>(const std::string& name,            \
                                   const T& default_value) const {     \
    if (!HasArgument(name)) {                                          \
      return default_value;                                            \
    }                                                                  \
    CHECK(arguments_.at(name).has_##fieldname());                      \
    return arguments_.at(name).fieldname();                            \
  }                                                                    \
  template <>                                                          \
  void Argument::AddSingleArgument<T>(const std::string& name,         \
                                      const T& value) {                \
    CHECK(!HasArgument(name)) << "Duplicated argument name: " << name; \
    arguments_[name] = {};                                             \
    arguments_[name].set_name(name);                                   \
    arguments_[name].set_##fieldname(value);                           \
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
    if (!HasArgument(name)) {                                               \
      return default_value;                                                 \
    }                                                                       \
    std::vector<T> values;                                                  \
    for (auto v : arguments_.at(name).fieldname()) {                        \
      values.push_back(v);                                                  \
    }                                                                       \
    return values;                                                          \
  }                                                                         \
  template <>                                                               \
  void Argument::AddRepeatedArgument<T>(const std::string& name,            \
                                        const std::vector<T>& value) {      \
    CHECK(!HasArgument(name)) << "Duplicated argument name: " << name;      \
    arguments_[name] = {};                                                  \
    arguments_[name].set_name(name);                                        \
    for (auto v : value) {                                                  \
      arguments_[name].add_##fieldname(v);                                  \
    }                                                                       \
  }

INSTANTIATE_REPEATED_ARGUMENT(v_f, float);
INSTANTIATE_REPEATED_ARGUMENT(v_i, int);
INSTANTIATE_REPEATED_ARGUMENT(v_i, bool);
INSTANTIATE_REPEATED_ARGUMENT(v_s, std::string);
#undef INSTANTIATE_REPEATED_ARGUMENT

const std::map<std::string, tron::Argument>& Argument::GetArguments() const {
  return arguments_;
}

}  // namespace Algorithm
