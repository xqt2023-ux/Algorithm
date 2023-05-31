#ifndef SRC_ALGORITHM_EXTRACT_MODULE_HPP_
#define SRC_ALGORITHM_EXTRACT_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

struct ExtractObject {
  std::map<std::string, VecFloat> values;
  std::map<std::string, VecInt> shapes;
};

using CallbackFunc = std::function<void(const std::vector<std::map<std::string, VecFloat>>&,
                                        const std::vector<std::map<std::string, VecInt>>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using ExtractExchange = IMethodExchange<CallbackFunc, ExtractObject>;

class IExtractMethod : public IMethod {
 public:
  explicit IExtractMethod(const Argument& argument) : IMethod(argument) {}

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto extract_exchange = std::dynamic_pointer_cast<ExtractExchange>(exchange);
    CHECK_NOTNULL(extract_exchange);

    objects_.insert(objects_.end(), extract_exchange->results.begin(),
                    extract_exchange->results.end());

    if (extract_exchange->callback_func) {
      CHECK_EQ(objects_.size(), extract_exchange->num_input);
      std::vector<std::map<std::string, VecFloat>> values;
      std::vector<std::map<std::string, VecInt>> shapes;
      for (auto& object : objects_) {
        values.push_back(std::move(object.values));
        shapes.push_back(std::move(object.shapes));
      }
      extract_exchange->callback_func(values, shapes);
      objects_.clear();
    }

    return exchange;
  }

  std::vector<ExtractObject> objects_;
};

#define REGISTER_EXTRACT_METHOD(name, ...) REGISTER_METHOD(Extract(name), __VA_ARGS__)

class ExtractModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(Extract);

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const T& input, const VecBoxF& boxes,
                              std::vector<std::map<std::string, VecFloat>>& Gvalues,
                              std::vector<std::map<std::string, VecInt>>& Gshapes) {
    Run(ConvertInputs(input, boxes), Gvalues, Gshapes);
  }

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<T>& inputs,
                              std::vector<std::map<std::string, VecFloat>>& Gvalues,
                              std::vector<std::map<std::string, VecInt>>& Gshapes) {
    std::promise<void> barrier;
    const CallbackFunc& callback_func =
        [&Gvalues, &Gshapes, &barrier](
            const std::vector<std::map<std::string, VecFloat>>& Gvalues_cb,
            const std::vector<std::map<std::string, VecInt>>& Gshapes_cb) {
          Gvalues = Gvalues_cb, Gshapes = Gshapes_cb;
          barrier.set_value();
        };

    method_->PredictAsync(ConvertInputs(inputs), callback_func);

    barrier.get_future().wait();
  }

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<std::shared_ptr<T>>& inputs,
                              const CallbackFunc& callback_func) {
    method_->PredictAsync(inputs, callback_func);
  }
};

#define TEMPLATE_EXTRACT_MODULE_RUN_FUNCTION(...) \
  TEMPLATE_MODULE_RUN_FUNCTION(ExtractModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_EXTRACT_MODULE_HPP_
