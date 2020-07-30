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
    if (thread_pool_->empty()) {
      sync_tasks_.push(std::move(
          std::bind(std::forward<F>(f), std::forward<Args>(args)...)));
    } else {
      async_tasks_.push(std::move(thread_pool_->enqueue(
          std::forward<F>(f), std::forward<Args>(args)...)));
    }
  }

  int sync(int max_block_size = 1) {
    std::unique_lock<std::mutex> lock{lock_};
    if (thread_pool_->empty()) {
      for (int n = 0; n < max_block_size; ++n) {
        if (sync_tasks_.empty()) return n;
        sync_tasks_.front()();
        sync_tasks_.pop();
      }
    } else {
      for (int n = 0; n < max_block_size; ++n) {
        if (async_tasks_.empty()) return n;
        async_tasks_.front().get();
        async_tasks_.pop();
      }
    }
    return max_block_size;
  }

  void clear() {
    std::unique_lock<std::mutex> lock{lock_};
    std::queue<std::future<void>> empty_async_tasks;
    std::swap(async_tasks_, empty_async_tasks);
    std::queue<std::function<void()>> empty_sync_tasks;
    std::swap(sync_tasks_, empty_sync_tasks);
  }

  size_t size() const {
    return thread_pool_->empty() ? sync_tasks_.size() : async_tasks_.size();
  }

  bool empty() const {
    return thread_pool_->empty() ? sync_tasks_.empty() : async_tasks_.empty();
  }

 private:
  std::mutex lock_;
  std::queue<std::future<void>> async_tasks_;
  std::queue<std::function<void()>> sync_tasks_;
  std::shared_ptr<ThreadPool> thread_pool_ = nullptr;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_WORKER_HPP_
