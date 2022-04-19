#ifndef SRC_ALGORITHM_RUNNER_HPP_
#define SRC_ALGORITHM_RUNNER_HPP_

#include "algorithm.hpp"

#include "common/queue.hpp"

#include <future>
#include <list>

namespace Algorithm {

template <typename T>
class Runner {
 public:
  explicit Runner(const Argument& argument) {
    queue_sizes_ = argument.GetRepeatedArgument<int>("queue_sizes");
    queues_ = {
        std::make_shared<Queue<T>>(queue_sizes_.empty() ? 0 : queue_sizes_[0])};
  }

  ~Runner() {
    stop_.store(true);

    for (auto& queue : queues_) {
      queue->cancel_pops();
    }

    for (const auto& task : futures_) {
      if (task.valid()) {
        task.wait();
      }
    }
  }

  void FeedInput(const T& exchange) { queues_.front()->push(exchange); }

  template <typename F>
  Runner* Chain(F&& func) {
    CHECK(!is_ready_);
    static_assert(std::is_same<typename std::result_of<F(T)>::type, T>::value,
                  "func must have same input output type");
    auto queue_size =
        queue_sizes_.size() > queues_.size() ? queue_sizes_[queues_.size()] : 2;
    auto input = queues_.back(),
         output = std::make_shared<Queue<T>>(queue_size);
    futures_.push_back(std::async([this, func, input, output]() noexcept {
      while (!stop_.load()) {
        const auto& value = input->pop();
        if (input->valid()) {
          output->push(func(value));
        }
      }
    }));
    queues_.push_back(output);
    return this;
  }

  template <typename F>
  void Done(F&& func) {
    CHECK(!is_ready_);
    auto input = queues_.back();
    futures_.push_back(std::async([this, func, input]() noexcept {
      while (!stop_.load()) {
        const auto& value = input->pop();
        if (input->valid()) {
          func(value);
        }
      }
    }));
    is_ready_ = true;
  }

  bool IsReady() const { return is_ready_; }

 private:
  bool is_ready_ = false;
  std::atomic<bool> stop_{false};
  VecInt queue_sizes_;
  std::list<std::shared_ptr<Queue<T>>> queues_;
  std::list<std::future<void>> futures_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_RUNNER_HPP_
