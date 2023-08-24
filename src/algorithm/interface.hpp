#ifndef SRC_ALGORITHM_INTERFACE_HPP_
#define SRC_ALGORITHM_INTERFACE_HPP_

#include "algorithm.hpp"
#include "context.hpp"
#include "exchange.hpp"
#include "parallel.hpp"
#include "profiler.hpp"
#include "runner.hpp"
#include "version.hpp"
#include "worker.hpp"

#include "common/common.hpp"
#include "common/helper.hpp"
#include "common/io.hpp"
#include "common/log.hpp"
#include "common/registry.hpp"
#include "common/util.hpp"

#include "shadow/shadow.hpp"

#include "tron.pb.h"

#include <numeric>

namespace Algorithm {

template <typename T>
T shallow_crop(const T& src, const RectI& roi);

#if defined(USE_SMCV)

class AutoSMCV {
 public:
  explicit AutoSMCV(const std::string& config_str, const std::string& config_extra_str = "") {
    auto _config_str = config_str;
    if (!config_extra_str.empty()) {
      auto pos = _config_str.find_last_of('}');
      _config_str.insert(pos, ", " + config_extra_str);
    }
    auto res = sm_create_handle(&sm_handle_, _config_str.c_str());
    CHECK_EQ(res, sm_result_ok);
  }
  ~AutoSMCV() {
    auto res = sm_destroy_handle(&sm_handle_);
    CHECK_EQ(res, sm_result_ok);
  }

  template <typename F, typename... Args>
  void Run(F func, Args&&... args) {
    auto res = func(sm_handle_, args...);
    CHECK_EQ(res, sm_result_ok);
  }

  std::shared_ptr<sm_image> MakeSMImage(int height, int width, sm_image_format image_format) const {
    auto* image = new sm_image();
    auto res = sm_create_image(sm_handle_, height, width, image_format, image);
    CHECK_EQ(res, sm_result_ok);
    return std::shared_ptr<sm_image>{image, [this](sm_image* image) {
                                       auto res = sm_destroy_image(sm_handle_, image);
                                       CHECK_EQ(res, sm_result_ok);
                                       delete image;
                                     }};
  }

 private:
  sm_handle_t sm_handle_ = nullptr;
};

inline DataLocation get_data_location(const sm_image& src) {
  switch (src.location) {
    case sm_data_location_device:
      return DataLocation::kDevice;
    default:
      return DataLocation::kHost;
  }
}

#endif

template <typename T>
T align_lo(T size, size_t align) {
  return static_cast<size_t>(static_cast<size_t>(size) & ~(align - 1));
}

class AutoProfiler {
 public:
  AutoProfiler(std::string name, std::shared_ptr<IProfiler> profiler)
      : name_(std::move(name)), profiler_(std::move(profiler)) {
    if (profiler_ != nullptr) {
      profiler_->tic(name_);
    }
  }
  ~AutoProfiler() {
    if (profiler_ != nullptr) {
      profiler_->toc(name_);
    }
  }

 private:
  std::string name_;
  std::shared_ptr<IProfiler> profiler_;
};

#define INJECT_PROFILER(Name, Profiler) \
  AutoProfiler ALGORITHM_ANONYMOUS_VARIABLE(l_auto_profiler)(Name, Profiler)

extern const Shadow::Argument& GetArgument(const Argument& argument);

}  // namespace Algorithm

namespace Algorithm {

using PipeLineCreator = std::function<std::shared_ptr<IPipeLine>()>;

std::shared_ptr<IPipeLine> CreatePipeLine(const std::string& pipeline_type,
                                          const Argument& argument = {});

ALGORITHM_DECLARE_REGISTRY(PipeLineRegistry, IPipeLine, const Argument&);

#define REGISTER_PIPELINE(name, ...) ALGORITHM_REGISTER_CLASS(PipeLineRegistry, name, __VA_ARGS__)

}  // namespace Algorithm

namespace Algorithm {

template <typename T>
struct RunCallback;

template <typename R, typename... Args>
struct RunCallback<std::function<R(Args...)>> {
  template <typename F>
  static R Run(const F& callback_func) {
    return callback_func(Args{}...);
  }
};

class IMethod {
 public:
  explicit IMethod(const Argument& argument) {
    max_batch_size_ = argument.GetSingleArgument<int>("max_batch_size", max_batch_size_);
    pipeline_type_ =
        argument.GetSingleArgument<std::string>("pipeline_type", "SMCVResizeCPUPipeLine");
    pipeline_info_ = argument.GetSingleArgument<std::string>("pipeline_info", "");
    worker_ = std::make_shared<Worker>(argument.GetSingleArgument<int>("max_pipeline_thread", 0));
    parallel_ =
        CreateParallel(argument.GetSingleArgument<std::string>("parallel_type", "ThreadPool"),
                       argument.GetSingleArgument<int>("max_parallel_thread", 0));
#if defined(USE_CUDA)
    context_ = CreateContext<DeviceType::kCUDA>(argument);
#else
    context_ = CreateContext<DeviceType::kCPU>(argument);
#endif
    runner_ = std::make_shared<Runner<iexchange_sp>>(argument);
  }
  virtual ~IMethod() = default;

  virtual bool SupportExternalPipeLine() const { return true; }

  void SetPipeLine(const PipeLineCreator& pipeline_creator) {
    std::vector<std::shared_ptr<IPipeLine>> pipelines;
    for (int b = 0; b < max_batch_size_; ++b) {
      pipelines.push_back(pipeline_creator());
    }
    SetPipeLine(pipelines);
  }

  void SetPipeLine(const std::shared_ptr<IPipeLine>& pipeline) {
    SetPipeLine(std::vector<std::shared_ptr<IPipeLine>>(max_batch_size_, pipeline));
  }

  void SetPipeLine(const std::vector<std::shared_ptr<IPipeLine>>& pipelines) {
    const auto& pipeline_name = pipelines.back()->Name();
    if (pipeline_name.find("OpenCV") != std::string::npos) {
      pipelines_["OpenCV"] = pipelines;
    } else if (pipeline_name.find("SMCV") != std::string::npos) {
      pipelines_["SMCV"] = pipelines;
    } else {
      LOG(FATAL) << "Unsupported pipeline: " << pipeline_name
                 << ", currently only support OpenCV or SMCV pipeline";
    }
  }

  void SetProfiler(const std::shared_ptr<IProfiler>& profiler) { profiler_ = profiler; }

  const Argument& GetNetworkArgument() { return argument_; }

  virtual VecString GetNetworkInputNames() const = 0;

  virtual VecString GetNetworkInputTypes() const = 0;

  virtual VecString GetNetworkInputFormats() const = 0;

  virtual std::vector<VecInt> GetNetworkInputShapes() const = 0;

  void StartRunner() {
    if (!runner_->IsReady()) {
      runner_
          ->Chain([this](const iexchange_sp& input) {
            INJECT_PROFILER("PreProcess", input->profiler);
            return input->num_input > 0 ? PreProcess(input) : input;
          })
          ->Chain([this](const iexchange_sp& input) {
            INJECT_PROFILER("ForwardProcess", input->profiler);
            return input->num_input > 0 ? ForwardProcess(input) : input;
          })
          ->Chain([this](const iexchange_sp& input) {
            INJECT_PROFILER("PostProcess", input->profiler);
            return input->num_input > 0 ? PostProcess(input) : input;
          })
          ->Chain([this](const iexchange_sp& input) {
            INJECT_PROFILER("CallbackProcess", input->profiler);
            if (input->num_input == 0) {
              std::dynamic_pointer_cast<ICallbackExchange<std::function<void()>>>(input)
                  ->callback_func();
              return input;
            }
            return CallbackProcess(input);
          })
          ->Done([this](const iexchange_sp& input) {
            auto profiler = std::dynamic_pointer_cast<Profiler>(profiler_);
            if (input->num_input > 0 && profiler != nullptr) {
              CHECK_NOTNULL(input->profiler);
              profiler->merge(*std::dynamic_pointer_cast<Profiler>(input->profiler));
            }
          });
    }
  }

  void StopRunner() { runner_.reset(); }

  template <typename T, typename F>
  void PredictAsync(const std::vector<T>& inputs, const F& callback_func) {
    StartRunner();

    CHECK_NOTNULL(callback_func);
    int count = 0, num_input = static_cast<int>(inputs.size());
    for (auto batch : Helper::SplitBatch(num_input, max_batch_size_)) {
      auto exchange = std::make_shared<ICallbackExchange<F>>();
      for (int b = 0; b < batch; ++b) {
        exchange->AddInput(inputs[count++]);
      }
      exchange->batch_size = batch;
      exchange->num_input = num_input;
      exchange->callback_func = count == num_input ? callback_func : nullptr;
      auto profiler = std::dynamic_pointer_cast<Profiler>(profiler_);
      if (profiler != nullptr) {
        exchange->profiler = std::make_shared<Profiler>(profiler->enable(), profiler->slide_size());
      } else {
        exchange->profiler = profiler_;
      }
      runner_->FeedInput(exchange);
    }

    if (inputs.empty()) {
      auto exchange = std::make_shared<ICallbackExchange<std::function<void()>>>();
      exchange->callback_func = [callback_func]() { RunCallback<F>::Run(callback_func); };
      exchange->profiler = profiler_;
      runner_->FeedInput(exchange);
    }
  }

 protected:
  virtual iexchange_sp PreProcess(const iexchange_sp& exchange) {
    CHECK_NOTNULL(exchange);

    auto in_str = GetNetworkInputNames()[0];
    auto in_type = GetNetworkInputTypes()[0];
    auto in_format = GetNetworkInputFormats()[0];
    auto in_shape = GetNetworkInputShapes()[0];

    auto num_data = std::accumulate(in_shape.begin() + 1, in_shape.end(), 1, std::multiplies<>()) *
                    GetElementSize(in_type) / GetDataLengthDiv(in_format);

    std::shared_ptr<std::uint8_t> in_data = nullptr;

    if (!exchange->im_mats.empty()) {
      in_data = AllocateData<std::uint8_t>(exchange->batch_size * num_data, DataLocation::kHost);
      for (int n = 0; n < exchange->batch_size; ++n) {
        worker_->enqueue([](const std::shared_ptr<IPipeLine>& pipeline, const cv::Mat& im_mat,
                            void* data) { pipeline->Run({&im_mat}, {data}); },
                         pipelines_.at("OpenCV")[n], *exchange->im_mats[n],
                         in_data.get() + n * num_data);
      }
    }

#if defined(USE_SMCV)
    if (!exchange->im_srcs.empty()) {
      in_data = AllocateData<std::uint8_t>(exchange->batch_size * num_data,
                                           get_data_location(*exchange->im_srcs.back()));
      for (int n = 0; n < exchange->batch_size; ++n) {
        worker_->enqueue(
            [](const std::shared_ptr<IPipeLine>& pipeline, const sm_image& im_src, void* stream,
               void* data) {
              pipeline->Run({&im_src, stream}, {data});
            },
            pipelines_.at("SMCV")[n], *exchange->im_srcs[n], context_->stream(),
            in_data.get() + n * num_data);
      }
    }
#endif

    CHECK_NOTNULL(in_data);

    CHECK_EQ(exchange->batch_size, worker_->sync(max_batch_size_));
    CHECK(worker_->empty());

    in_shape[0] = exchange->batch_size;

    exchange->in_data_map = {{in_str, in_data}};
    exchange->in_shape_map = {{in_str, in_shape}};

    return exchange;
  }

  virtual iexchange_sp ForwardProcess(const iexchange_sp& exchange) = 0;
  virtual iexchange_sp PostProcess(const iexchange_sp& exchange) = 0;
  virtual iexchange_sp CallbackProcess(const iexchange_sp& exchange) = 0;

  template <typename T>
  std::shared_ptr<T> AllocateData(size_t size, DataLocation data_location = DataLocation::kHost) {
    auto memory_pool = context_->allocator()->memory_pool(data_location);
    return std::shared_ptr<T>(static_cast<T*>(memory_pool->malloc(size * sizeof(T))),
                              [memory_pool](void* ptr) {
                                if (ptr != nullptr) {
                                  memory_pool->free(ptr);
                                }
                              });
  }

  static int GetElementSize(const std::string& data_type) {
    if (data_type == "int64") {
      return static_cast<int>(sizeof(std::int64_t));
    } else if (data_type == "int32") {
      return static_cast<int>(sizeof(std::int32_t));
    } else if (data_type == "int16") {
      return static_cast<int>(sizeof(std::int16_t));
    } else if (data_type == "int8") {
      return static_cast<int>(sizeof(std::int8_t));
    } else if (data_type == "uint64") {
      return static_cast<int>(sizeof(std::uint64_t));
    } else if (data_type == "uint32") {
      return static_cast<int>(sizeof(std::uint32_t));
    } else if (data_type == "uint16") {
      return static_cast<int>(sizeof(std::uint16_t));
    } else if (data_type == "uint8") {
      return static_cast<int>(sizeof(std::uint8_t));
    } else if (data_type == "float") {
      return static_cast<int>(sizeof(float));
    } else if (data_type == "bool") {
      return static_cast<int>(sizeof(bool));
    } else {
      return 0;
    }
  }

  static int GetDataLengthDiv(const std::string& format) {
    return (format == "nv12" || format == "yuv420p") ? 2 : 1;
  }

  int max_batch_size_ = 8;

  Argument argument_;

  std::string pipeline_type_, pipeline_info_;

  std::shared_ptr<IProfiler> profiler_ = nullptr;
  std::shared_ptr<Worker> worker_ = nullptr;
  std::map<std::string, std::vector<std::shared_ptr<IPipeLine>>> pipelines_;
  std::shared_ptr<IParallel> parallel_ = nullptr;
  std::shared_ptr<IContext> context_ = nullptr;
  std::shared_ptr<Runner<iexchange_sp>> runner_ = nullptr;
};

std::shared_ptr<IMethod> CreateMethod(const std::string& module_name,
                                      const tron::MetaNetParam& meta_net_param,
                                      const Argument& argument);

ALGORITHM_DECLARE_REGISTRY(MethodRegistry, IMethod, const tron::MetaNetParam&, const Argument&);

#define REGISTER_METHOD(name, ...) ALGORITHM_REGISTER_CLASS(MethodRegistry, name, __VA_ARGS__)

}  // namespace Algorithm

namespace Algorithm {

class IModule {
 public:
  explicit IModule(const Argument& argument) {
    profiler_ =
        std::make_shared<Profiler>(argument.GetSingleArgument<bool>("enable_profiler", false),
                                   argument.GetSingleArgument<int>("slide_size", 0));
  }
  virtual ~IModule() { method_->StopRunner(); }

  void SetPipeLine(const PipeLineCreator& pipeline_creator) {
    CHECK(method_->SupportExternalPipeLine()) << "External pipeline is not supported";
    method_->SetPipeLine(pipeline_creator);
  }

  void SetPipeLine(const std::shared_ptr<IPipeLine>& pipeline) {
    CHECK(method_->SupportExternalPipeLine()) << "External pipeline is not supported";
    method_->SetPipeLine(pipeline);
  }

  void SetProfiler(const std::shared_ptr<IProfiler>& profiler) {
    CHECK_NOTNULL(profiler);
    profiler_ = profiler;
    method_->SetProfiler(profiler);
  }

  std::shared_ptr<IProfiler> GetProfiler() const { return profiler_; }

  const Argument& GetNetworkArgument() const { return method_->GetNetworkArgument(); }

  VecString GetNetworkInputNames() const { return method_->GetNetworkInputNames(); }

  VecString GetNetworkInputTypes() const { return method_->GetNetworkInputTypes(); }

  std::vector<VecInt> GetNetworkInputShapes() const { return method_->GetNetworkInputShapes(); }

 protected:
  template <typename T>
  static std::vector<T> ConvertInputs(const T& input, const VecBoxF& boxes) {
    std::vector<T> inputs;
    for (const auto& box : boxes) {
      inputs.push_back(shallow_crop(input, box.rect<int>()));
    }
    return inputs;
  }

  template <typename T>
  static std::vector<std::shared_ptr<T>> ConvertInputs(const std::vector<T>& inputs) {
    std::vector<std::shared_ptr<T>> _inputs;
    for (const auto& input : inputs) {
      _inputs.push_back(std::make_shared<T>(input));
    }
    return _inputs;
  }

  std::shared_ptr<IProfiler> profiler_ = nullptr;
  std::shared_ptr<IMethod> method_ = nullptr;
};

#define INSTANTIATE_MODULE(M)                                                                      \
  template <>                                                                                      \
  ModuleHandle<M>::ModuleHandle(const void* meta_net_data, int meta_net_data_size,                 \
                                const Argument& argument) {                                        \
    tron::MetaNetParam meta_net_param;                                                             \
    CHECK(IO::ReadProtoFromArray(meta_net_data, meta_net_data_size, &meta_net_param));             \
    impl_ = std::make_shared<M>(meta_net_param, argument);                                         \
  }                                                                                                \
  template <>                                                                                      \
  template <typename... Args>                                                                      \
  void ModuleHandle<M>::Run(Args&&... args) {                                                      \
    INJECT_PROFILER(#M, impl_->GetProfiler());                                                     \
    impl_->Run(std::forward<Args>(args)...);                                                       \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, const PipeLineCreator& pipeline_creator) {    \
    CHECK_EQ(name, "SetPipeLine");                                                                 \
    impl_->SetPipeLine(pipeline_creator);                                                          \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, const std::shared_ptr<IPipeLine>& pipeline) { \
    CHECK_EQ(name, "SetPipeLine");                                                                 \
    impl_->SetPipeLine(pipeline);                                                                  \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, const std::shared_ptr<IProfiler>& profiler) { \
    CHECK_EQ(name, "SetProfiler");                                                                 \
    impl_->SetProfiler(profiler);                                                                  \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, Argument& network_argument) {                 \
    CHECK_EQ(name, "GetNetworkArgument");                                                          \
    network_argument = impl_->GetNetworkArgument();                                                \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, VecString& network_input_infos) {             \
    if (name == "GetNetworkInputNames") {                                                          \
      network_input_infos = impl_->GetNetworkInputNames();                                         \
    } else if (name == "GetNetworkInputTypes") {                                                   \
      network_input_infos = impl_->GetNetworkInputTypes();                                         \
    } else {                                                                                       \
      LOG(FATAL) << "Unsupported function: " << name;                                              \
    }                                                                                              \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, std::vector<VecInt>& network_input_shapes) {  \
    CHECK_EQ(name, "GetNetworkInputShapes");                                                       \
    network_input_shapes = impl_->GetNetworkInputShapes();                                         \
  }                                                                                                \
  template <>                                                                                      \
  template <>                                                                                      \
  void ModuleHandle<M>::Run(const std::string& name, std::string& stats) {                         \
    CHECK_EQ(name, "GetStats");                                                                    \
    auto profiler = std::dynamic_pointer_cast<Profiler>(impl_->GetProfiler());                     \
    if (profiler != nullptr) {                                                                     \
      stats = profiler->get_stats_str();                                                           \
    }                                                                                              \
  }

#define DEFINE_MODULE_COMMON_FIELD(Type)                                           \
  Type##Module(const tron::MetaNetParam& meta_net_param, const Argument& argument) \
      : IModule(argument) {                                                        \
    method_ = CreateMethod(#Type, meta_net_param, argument);                       \
    CHECK_NOTNULL(method_);                                                        \
    method_->SetProfiler(GetProfiler());                                           \
  }

#define DECLARE_MODULE_RUN_FUNCTION(...) void Run(__VA_ARGS__)

#define TEMPLATE_MODULE_RUN_FUNCTION(M, ...)       \
  template void ModuleHandle<M>::Run(__VA_ARGS__); \
  template void M::Run(__VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_INTERFACE_HPP_
