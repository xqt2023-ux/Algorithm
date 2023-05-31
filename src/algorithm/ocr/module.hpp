#ifndef SRC_ALGORITHM_OCR_MODULE_HPP_
#define SRC_ALGORITHM_OCR_MODULE_HPP_

#include "algorithm/interface.hpp"

namespace Algorithm {

struct OCRObject {
  std::string content;
  VecFloat scores;
  std::map<std::string, VecFloat> values;
};

using CallbackFunc = std::function<void(const VecString&, const std::vector<VecFloat>&,
                                        const std::vector<std::map<std::string, VecFloat>>&)>;
using CallbackExchange = ICallbackExchange<CallbackFunc>;
using OCRExchange = IMethodExchange<CallbackFunc, OCRObject>;

class IOCRMethod : public IMethod {
 public:
  explicit IOCRMethod(const Argument& argument) : IMethod(argument) {}

 private:
  iexchange_sp CallbackProcess(const iexchange_sp& exchange) override {
    auto ocr_exchange = std::dynamic_pointer_cast<OCRExchange>(exchange);
    CHECK_NOTNULL(ocr_exchange);

    objects_.insert(objects_.end(), ocr_exchange->results.begin(), ocr_exchange->results.end());

    if (ocr_exchange->callback_func) {
      CHECK_EQ(objects_.size(), ocr_exchange->num_input);
      VecString contents;
      std::vector<VecFloat> scores;
      std::vector<std::map<std::string, VecFloat>> values;
      for (auto& object : objects_) {
        contents.push_back(std::move(object.content));
        scores.push_back(std::move(object.scores));
        values.push_back(std::move(object.values));
      }
      ocr_exchange->callback_func(contents, scores, values);
      objects_.clear();
    }

    return exchange;
  }

  std::vector<OCRObject> objects_;
};

#define REGISTER_OCR_METHOD(name, ...) REGISTER_METHOD(OCR(name), __VA_ARGS__)

class OCRModule : public IModule {
 public:
  DEFINE_MODULE_COMMON_FIELD(OCR);

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const T& input, const VecBoxF& boxes, VecString& Gcontents,
                              std::vector<VecFloat>& Gscores,
                              std::vector<std::map<std::string, VecFloat>>& Gvalues) {
    Run(ConvertInputs(input, boxes), Gcontents, Gscores, Gvalues);
  }

  template <typename T>
  DECLARE_MODULE_RUN_FUNCTION(const std::vector<T>& inputs, VecString& Gcontents,
                              std::vector<VecFloat>& Gscores,
                              std::vector<std::map<std::string, VecFloat>>& Gvalues) {
    std::promise<void> barrier;
    const CallbackFunc& callback_func =
        [&Gcontents, &Gscores, &Gvalues, &barrier](
            const VecString& Gcontents_cb, const std::vector<VecFloat>& Gscores_cb,
            const std::vector<std::map<std::string, VecFloat>>& Gvalues_cb) {
          Gcontents = Gcontents_cb, Gscores = Gscores_cb, Gvalues = Gvalues_cb;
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

#define TEMPLATE_OCR_MODULE_RUN_FUNCTION(...) TEMPLATE_MODULE_RUN_FUNCTION(OCRModule, __VA_ARGS__)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_OCR_MODULE_HPP_
