#include "algorithm/interface.hpp"

#include "pybind11/numpy.h"
#include "pybind11/stl.h"

namespace Algorithm {

namespace py = pybind11;

inline Argument parse_params(const py::kwargs& params,
                             const std::set<std::string>& ignored_keys = {}) {
  Argument arguments;
  for (const auto& param : params) {
    const auto& key = param.first.cast<std::string>();
    const auto& val = param.second;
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
        for (const auto& it : val) {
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
  return arguments;
}

template <typename T>
inline cv::Mat convert_array_to_mat(const py::array_t<T>& im_array) {
  CHECK_EQ(im_array.ndim(), 3);
  auto height = im_array.shape(0), width = im_array.shape(1),
       channel = im_array.shape(2);
  auto* im_data = const_cast<T*>(im_array.data());
  if (im_array.dtype().is(py::dtype::of<std::int8_t>())) {
    return cv::Mat(height, width, CV_8SC(channel), im_data).clone();
  } else if (im_array.dtype().is(py::dtype::of<std::uint8_t>())) {
    return cv::Mat(height, width, CV_8UC(channel), im_data).clone();
  } else if (im_array.dtype().is(py::dtype::of<float>())) {
    return cv::Mat(height, width, CV_32FC(channel), im_data).clone();
  } else {
    LOG(FATAL) << "Invalid template typename " << typeid(T).name();
  }
  return cv::Mat();
}

template <typename T>
inline std::vector<cv::Mat> convert_array_to_mat(
    const std::vector<py::array_t<T>>& im_arrays) {
  std::vector<cv::Mat> im_mats;
  for (const auto& im_array : im_arrays) {
    im_mats.push_back(std::move(convert_array_to_mat<T>(im_array)));
  }
  return im_mats;
}

template <typename T>
inline py::array_t<T> convert_mat_to_array(const cv::Mat& im_mat) {
  CHECK(im_mat.isContinuous());
  if (std::is_same<T, std::int8_t>::value) {
    CHECK_EQ(im_mat.type(), CV_8SC(im_mat.channels()));
  } else if (std::is_same<T, std::uint8_t>::value) {
    CHECK_EQ(im_mat.type(), CV_8UC(im_mat.channels()));
  } else if (std::is_same<T, float>::value) {
    CHECK_EQ(im_mat.type(), CV_32FC(im_mat.channels()));
  } else {
    LOG(FATAL) << "Invalid template typename " << typeid(T).name();
  }
  return py::array_t<T, py::array::c_style>(
      {im_mat.rows, im_mat.cols, im_mat.channels()},
      reinterpret_cast<T*>(im_mat.data));
}

template <typename T>
inline std::vector<py::array_t<T>> convert_mat_to_array(
    const std::vector<cv::Mat>& im_mats) {
  std::vector<py::array_t<T>> im_arrays;
  for (const auto& im_mat : im_mats) {
    im_arrays.push_back(std::move(convert_mat_to_array<T>(im_mat)));
  }
  return im_arrays;
}

class PyPipeLine : public IPipeLine {
 public:
  explicit PyPipeLine(py::object py_pipeline)
      : py_pipeline_(std::move(py_pipeline)) {
    CHECK(!py_pipeline_.is_none());
    CHECK(py::hasattr(py_pipeline_, "__call__"));
  }

  std::string Name() const override { return "PyPipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const cv::Mat*>(inputs[0]);
    auto& im_dst = *static_cast<cv::Mat*>(outputs[0]);

    CHECK(!im_src.empty());
    CHECK(im_src.type() == CV_8UC1 || im_src.type() == CV_8UC3);

    im_dst = convert_array_to_mat(
        py_pipeline_(convert_mat_to_array<std::uint8_t>(im_src))
            .cast<py::array_t<std::uint8_t>>());
  }

  bool CanRunAsync() const override { return false; }

 private:
  py::object py_pipeline_;
};

class PyModuleHandle {
 public:
  explicit PyModuleHandle(const std::string& model_path) {
    CHECK(ReadProtoFromBinaryFile(model_path, &meta_net_param_))
        << "Error when loading proto binary file: " << model_path;
  }

  template <typename T>
  std::shared_ptr<T> load(const py::kwargs& params) {
    const auto& arguments = parse_params(params);
    return std::make_shared<T>(get_meta_net_param(arguments), arguments);
  }

 private:
  tron::MetaNetParam get_meta_net_param(const Argument& arguments) {
    if (arguments.HasArgument("net_id")) {
      int net_id = arguments.GetSingleArgument<int>("net_id", 0);
      CHECK_GE(net_id, 0);
      CHECK_LT(net_id, meta_net_param_.network_size());
      const auto& method =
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

template <typename M>
class PyBaseModule {
 public:
  PyBaseModule(const tron::MetaNetParam& meta_net_param,
               const Argument& arguments) {
    module_ = std::make_shared<M>(meta_net_param, arguments);
  }

  void set_pipeline(const py::object& py_pipeline) {
    module_
        ->template Run<const std::string&, const std::shared_ptr<IPipeLine>&>(
            "SetPipeLine", std::make_shared<PyPipeLine>(py_pipeline));
  }

  std::string get_stats() const {
    std::string stats_str;
    module_->template Run<const std::string&, std::string&>("GetStats",
                                                            stats_str);
    return stats_str;
  }

 protected:
  std::shared_ptr<M> module_ = nullptr;
};

class PyDetectModule : public PyBaseModule<Detect> {
 public:
  using PyBaseModule<Detect>::PyBaseModule;

  std::vector<VecBoxF> run(
      const std::vector<py::array_t<std::uint8_t>>& im_arrays) {
    const auto& im_mats = convert_array_to_mat(im_arrays);

    std::vector<VecBoxF> Gboxes;
    module_->Run<const std::vector<cv::Mat>&, std::vector<VecBoxF>&>(im_mats,
                                                                     Gboxes);

    return Gboxes;
  }
};

class PyExtractModule : public PyBaseModule<Extract> {
 public:
  using PyBaseModule<Extract>::PyBaseModule;

  std::vector<std::map<std::string, py::array_t<float>>> run(
      const std::vector<py::array_t<std::uint8_t>>& im_arrays) {
    const auto& im_mats = convert_array_to_mat(im_arrays);

    std::vector<std::map<std::string, VecFloat>> Gvalues;
    module_->Run<const std::vector<cv::Mat>&,
                 std::vector<std::map<std::string, VecFloat>>&>(im_mats,
                                                                Gvalues);

    std::vector<std::map<std::string, py::array_t<float>>> Gresults;
    for (const auto& values : Gvalues) {
      std::map<std::string, py::array_t<float>> results;
      for (const auto& it : values) {
        results.insert(
            {it.first, py::array_t<float>(it.second.size(), it.second.data())});
      }
      Gresults.push_back(std::move(results));
    }

    return Gresults;
  }
};

class PyLandmarkModule : public PyBaseModule<Landmark> {
 public:
  using PyBaseModule<Landmark>::PyBaseModule;

  std::vector<VecPolygonF> run(
      const std::vector<py::array_t<std::uint8_t>>& im_arrays) {
    const auto& im_mats = convert_array_to_mat(im_arrays);

    std::vector<VecPolygonF> Gpolygons;
    module_->Run<const std::vector<cv::Mat>&, std::vector<VecPolygonF>&>(
        im_mats, Gpolygons);

    return Gpolygons;
  }
};

class PyMapModule : public PyBaseModule<Map> {
 public:
  using PyBaseModule<Map>::PyBaseModule;

  std::vector<py::array_t<float>> run(
      const std::vector<py::array_t<std::uint8_t>>& im_arrays) {
    const auto& im_mats = convert_array_to_mat(im_arrays);

    std::vector<cv::Mat> maps;
    module_->Run<const std::vector<cv::Mat>&, std::vector<cv::Mat>&>(im_mats,
                                                                     maps);

    return convert_mat_to_array<float>(maps);
  }
};

class PyOCRModule : public PyBaseModule<OCR> {
 public:
  using PyBaseModule<OCR>::PyBaseModule;

  std::vector<py::tuple> run(
      const std::vector<py::array_t<std::uint8_t>>& im_arrays) {
    const auto& im_mats = convert_array_to_mat(im_arrays);

    VecString Gcontents;
    std::vector<VecFloat> Gscores;
    module_
        ->Run<const std::vector<cv::Mat>&, VecString&, std::vector<VecFloat>&>(
            im_mats, Gcontents, Gscores);

    std::vector<py::tuple> Gresults;
    for (int n = 0; n < Gcontents.size(); ++n) {
      const auto& contents = Gcontents[n];
      const auto& scores = Gscores[n];
      Gresults.push_back(std::move(py::make_tuple(
          contents, py::array_t<float>(scores.size(), scores.data()))));
    }

    return Gresults;
  }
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
      .def(py::init<const std::string&>(), "model_path"_a)
      .def("load_detect", &PyModuleHandle::load<PyDetectModule>)
      .def("load_extract", &PyModuleHandle::load<PyExtractModule>)
      .def("load_landmark", &PyModuleHandle::load<PyLandmarkModule>)
      .def("load_map", &PyModuleHandle::load<PyMapModule>)
      .def("load_ocr", &PyModuleHandle::load<PyOCRModule>);

#define DEFINE_PY_MODULE(Module)                                            \
  py::class_<Py##Module, std::shared_ptr<Py##Module>>(pyalgorithm, #Module) \
      .def("set_pipeline", &Py##Module::set_pipeline, "pipeline"_a)         \
      .def("get_stats", &Py##Module::get_stats)                             \
      .def("run", &Py##Module::run, "data"_a);

  DEFINE_PY_MODULE(DetectModule);
  DEFINE_PY_MODULE(ExtractModule);
  DEFINE_PY_MODULE(LandmarkModule);
  DEFINE_PY_MODULE(MapModule);
  DEFINE_PY_MODULE(OCRModule);
}

}  // namespace Algorithm
