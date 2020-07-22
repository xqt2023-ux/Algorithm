#ifndef SRC_ALGORITHM_WORKER_HPP_
#define SRC_ALGORITHM_WORKER_HPP_

#include "common/thread_pool.hpp"

namespace Algorithm {

class Worker {
 public:
  explicit Worker(int num_threads = 1) {
    thread_pool_ = std::make_shared<ThreadPool>(num_threads);
  }

  template <typename F, typename... Args>
  void enqueue(F&& f, Args&&... args) {
    std::unique_lock<std::mutex> lock{lock_};
    queue_.push(std::move(thread_pool_->enqueue(std::forward<F>(f),
                                                std::forward<Args>(args)...)));
  }

  int sync(int max_block_size = 1) {
    std::unique_lock<std::mutex> lock{lock_};
    for (int n = 0; n < max_block_size; ++n) {
      if (queue_.empty()) return n;
      queue_.front().get();
      queue_.pop();
    }
    return max_block_size;
  }

  void clear() {
    std::unique_lock<std::mutex> lock{lock_};
    std::queue<std::future<void>> empty;
    std::swap(queue_, empty);
  }

  size_t size() const { return queue_.size(); }

  bool empty() const { return queue_.empty(); }

 private:
  std::mutex lock_;
  std::queue<std::future<void>> queue_;
  std::shared_ptr<ThreadPool> thread_pool_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_WORKER_HPP_
