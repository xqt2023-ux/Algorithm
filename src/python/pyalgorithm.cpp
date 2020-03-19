#include "algorithm/interface.hpp"

#include "pybind11/numpy.h"
#include "pybind11/stl.h"

namespace Algorithm {

namespace py = pybind11;

inline Argument parse_params(const py::kwargs &params,
                             const std::set<std::string> &ignored_keys = {}) {
  Argument arguments;
  for (const auto &param : params) {
    const auto &key = param.first.cast<std::string>();
    const auto &val = param.second;
    if (ignored_keys.count(key)) continue;
    if (val.is_none()) continue;
    if (py::isinstance<py::bool_>(val)) {
      arguments.AddSingleArgument<bool>(key, val.cast<bool>());
    } else if (py::isinstance<py::int_>(val)) {
      arguments.AddSingleArgument<int>(key, val.cast<int>());
    } else if (py::isinstance<py::float_>(val)) {
      arguments.AddSingleArgument<float>(key, val.cast<float>());
    } else if (py::isinstance<py::str>(val)) {
      arguments.AddSingleArgument<std::string>(key, val.cast<std::string>());
    } else if (py::isinstance<py::list>(val) ||
               py::isinstance<py::tuple>(val)) {
      if (py::len(val) > 0) {
        bool is_bool = false, is_int = false, is_float = false,
             is_string = false;
        for (const auto &it : val) {
          if (py::isinstance<py::bool_>(it)) {
            is_bool = true;
          } else if (py::isinstance<py::int_>(it)) {
            is_int = true;
          } else if (py::isinstance<py::float_>(it)) {
            is_float = true;
          } else if (py::isinstance<py::str>(it)) {
            is_string = true;
          } else {
            LOG(FATAL) << "Value in list param " << key
                       << " has unsupported type " << val.get_type();
          }
        }
        if (is_bool && !is_int && !is_float && !is_string) {
          arguments.AddRepeatedArgument<bool>(key, val.cast<VecBool>());
        } else if (!is_bool && is_int && !is_float && !is_string) {
          arguments.AddRepeatedArgument<int>(key, val.cast<VecInt>());
        } else if (!is_bool && !is_int && is_float && !is_string) {
          arguments.AddRepeatedArgument<float>(key, val.cast<VecFloat>());
        } else if (!is_bool && !is_int && !is_float && is_string) {
          arguments.AddRepeatedArgument<std::string>(key,
                                                     val.cast<VecString>());
        } else {
          LOG(FATAL) << "Value in list param " << key
                     << " must have the same type";
        }
      }
    } else {
      LOG(FATAL) << "Param " << key << " has unsupported type "
                 << val.get_type();
    }
  }
  return std::move(arguments);
}

inline std::vector<cv::Mat> convert_array_to_mat(
    const std::vector<py::array_t<unsigned char>> &im_arrays) {
  std::vector<cv::Mat> im_mats;
  for (const auto &im_array : im_arrays) {
    VecInt im_shape;
    for (int d = 0; d < im_array.ndim(); ++d) {
      im_shape.push_back(static_cast<int>(im_array.shape(d)));
    }
    CHECK_EQ(im_shape.size(), 3);
    int height = im_shape[0], width = im_shape[1], channel = im_shape[2];
    auto *im_data = const_cast<unsigned char *>(im_array.data());
    if (channel == 1) {
      im_mats.emplace_back(height, width, CV_8UC1, im_data);
    } else if (channel == 3) {
      im_mats.emplace_back(height, width, CV_8UC3, im_data);
    } else {
      LOG(FATAL) << "Unsupported number of channels: " << channel;
    }
  }
  return std::move(im_mats);
}

inline std::vector<py::array_t<float>> convert_mat_to_array(
    const std::vector<cv::Mat> &im_mats) {
  std::vector<py::array_t<float>> im_arrays;
  for (const auto &im_mat : im_mats) {
    auto im_h = im_mat.rows, im_w = im_mat.cols, im_c = im_mat.channels();
    CHECK_EQ(im_mat.type(), CV_32FC1);
    im_arrays.emplace_back(VecInt{im_h, im_w, im_c},
                           reinterpret_cast<float *>(im_mat.data));
  }
  return std::move(im_arrays);
}

class PyModuleHandle {
 public:
  explicit PyModuleHandle(const std::string &model_path) {
    CHECK(ReadProtoFromBinaryFile(model_path, &meta_net_param_))
        << "Error when loading proto binary file: " << model_path;
  }

  template <typename T>
  std::shared_ptr<T> load(const py::kwargs &params) {
    const auto &arguments = parse_params(params);
    return std::make_shared<T>(get_meta_net_param(arguments), arguments);
  }

 private:
  tron::MetaNetParam get_meta_net_param(const Argument &arguments) {
    if (arguments.HasArgument("net_id")) {
      int net_id = arguments.GetSingleArgument<int>("net_id", 0);
      CHECK_GE(net_id, 0);
      CHECK_LT(net_id, meta_net_param_.network_size());
      const auto &method =
          arguments.GetSingleArgument<std::string>("method", "");
      CHECK(!method.empty());
      tron::MetaNetParam meta_net_param;
      meta_net_param.add_network()->CopyFrom(meta_net_param_.network(net_id));
      meta_net_param.mutable_model_info()->set_method(method);
      return meta_net_param;
    }
    return meta_net_param_;
  }

  tron::MetaNetParam meta_net_param_;
};

#define DEFINE_PY_MODULE_COMMON_FIELD(Type)                                  \
  Py##Type##Module(const tron::MetaNetParam &meta_net_param,                 \
                   const Argument &arguments) {                              \
    module_ = std::make_shared<Type>(meta_net_param, arguments);             \
  }                                                                          \
  std::string stats() const {                                                \
    std::string stats_str;                                                   \
    module_->Run<const std::string &, std::string &>("GetStats", stats_str); \
    return std::move(stats_str);                                             \
  }

class PyDetectModule {
 public:
  DEFINE_PY_MODULE_COMMON_FIELD(Detect);

  std::vector<VecBoxF> run(
      const std::vector<py::array_t<unsigned char>> &im_arrays) {
    const auto &im_mats = convert_array_to_mat(im_arrays);

    std::vector<VecBoxF> Gboxes;
    module_->Run<const std::vector<cv::Mat> &, std::vector<VecBoxF> &>(im_mats,
                                                                       Gboxes);

    return std::move(Gboxes);
  }

 private:
  std::shared_ptr<Detect> module_ = nullptr;
};

class PyExtractModule {
 public:
  DEFINE_PY_MODULE_COMMON_FIELD(Extract);

  std::vector<std::map<std::string, py::array_t<float>>> run(
      const std::vector<py::array_t<unsigned char>> &im_arrays) {
    const auto &im_mats = convert_array_to_mat(im_arrays);

    std::vector<std::map<std::string, VecFloat>> Gvalues;
    module_->Run<const std::vector<cv::Mat> &,
                 std::vector<std::map<std::string, VecFloat>> &>(im_mats,
                                                                 Gvalues);

    std::vector<std::map<std::string, py::array_t<float>>> Gresults;
    for (const auto &values : Gvalues) {
      std::map<std::string, py::array_t<float>> results;
      for (const auto &it : values) {
        results.insert(
            {it.first, py::array_t<float>(it.second.size(), it.second.data())});
      }
      Gresults.push_back(std::move(results));
    }

    return std::move(Gresults);
  }

 private:
  std::shared_ptr<Extract> module_ = nullptr;
};

class PyLandmarkModule {
 public:
  DEFINE_PY_MODULE_COMMON_FIELD(Landmark);

  std::vector<VecPolygonF> run(
      const std::vector<py::array_t<unsigned char>> &im_arrays) {
    const auto &im_mats = convert_array_to_mat(im_arrays);

    std::vector<VecPolygonF> Gpolygons;
    module_->Run<const std::vector<cv::Mat> &, std::vector<VecPolygonF> &>(
        im_mats, Gpolygons);

    return std::move(Gpolygons);
  }

 private:
  std::shared_ptr<Landmark> module_ = nullptr;
};

class PyMapModule {
 public:
  DEFINE_PY_MODULE_COMMON_FIELD(Map);

  std::vector<py::array_t<float>> run(
      const std::vector<py::array_t<unsigned char>> &im_arrays) {
    const auto &im_mats = convert_array_to_mat(im_arrays);

    std::vector<cv::Mat> maps;
    module_->Run<const std::vector<cv::Mat> &, std::vector<cv::Mat> &>(im_mats,
                                                                       maps);

    return std::move(convert_mat_to_array(maps));
  }

 private:
  std::shared_ptr<Map> module_ = nullptr;
};

class PyOCRModule {
 public:
  DEFINE_PY_MODULE_COMMON_FIELD(OCR);

  std::vector<py::tuple> run(
      const std::vector<py::array_t<unsigned char>> &im_arrays) {
    const auto &im_mats = convert_array_to_mat(im_arrays);

    VecString Gcontents;
    std::vector<VecFloat> Gscores;
    module_->Run<const std::vector<cv::Mat> &, VecString &,
                 std::vector<VecFloat> &>(im_mats, Gcontents, Gscores);

    std::vector<py::tuple> Gresults;
    for (int n = 0; n < Gcontents.size(); ++n) {
      const auto &contents = Gcontents[n];
      const auto &scores = Gscores[n];
      Gresults.push_back(std::move(py::make_tuple(
          contents, py::array_t<float>(scores.size(), scores.data()))));
    }

    return std::move(Gresults);
  }

 private:
  std::shared_ptr<OCR> module_ = nullptr;
};

using namespace pybind11::literals;

PYBIND11_MODULE(pyalgorithm, pyalgorithm) {
  pyalgorithm.attr("__version__") = ALGORITHM_VERSION_STRING;

  pyalgorithm.def("methods", []() { return MethodRegistry()->Keys(); });

  py::class_<PointF>(pyalgorithm, "Point")
      .def(py::init<>())
      .def_readwrite("x", &PointF::x)
      .def_readwrite("y", &PointF::y)
      .def_readwrite("score", &PointF::score);

  py::class_<RectF>(pyalgorithm, "Rect")
      .def(py::init<>())
      .def_readwrite("x", &RectF::x)
      .def_readwrite("y", &RectF::y)
      .def_readwrite("w", &RectF::w)
      .def_readwrite("h", &RectF::h);

  py::class_<BoxF>(pyalgorithm, "Box")
      .def(py::init<>())
      .def("rect", &BoxF::rect<float>)
      .def_readwrite("xmin", &BoxF::xmin)
      .def_readwrite("ymin", &BoxF::ymin)
      .def_readwrite("xmax", &BoxF::xmax)
      .def_readwrite("ymax", &BoxF::ymax)
      .def_readwrite("score", &BoxF::score)
      .def_readwrite("label", &BoxF::label);

  py::class_<PolygonF>(pyalgorithm, "Polygon")
      .def(py::init<>())
      .def_readwrite("points", &PolygonF::points)
      .def_readwrite("score", &PolygonF::score)
      .def_readwrite("label", &PolygonF::label);

  py::class_<PyModuleHandle>(pyalgorithm, "ModuleHandle")
      .def(py::init<const std::string &>(), "model_path"_a)
      .def("load_detect", &PyModuleHandle::load<PyDetectModule>)
      .def("load_extract", &PyModuleHandle::load<PyExtractModule>)
      .def("load_landmark", &PyModuleHandle::load<PyLandmarkModule>)
      .def("load_map", &PyModuleHandle::load<PyMapModule>)
      .def("load_ocr", &PyModuleHandle::load<PyOCRModule>);

#define DEFINE_PY_MODULE(Module)                                            \
  py::class_<Py##Module, std::shared_ptr<Py##Module>>(pyalgorithm, #Module) \
      .def("stats", &Py##Module::stats)                                     \
      .def("run", &Py##Module::run, "data"_a);

  DEFINE_PY_MODULE(DetectModule);
  DEFINE_PY_MODULE(ExtractModule);
  DEFINE_PY_MODULE(LandmarkModule);
  DEFINE_PY_MODULE(MapModule);
  DEFINE_PY_MODULE(OCRModule);
}

}  // namespace Algorithm
