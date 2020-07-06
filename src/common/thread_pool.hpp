#ifndef SRC_COMMON_THREAD_POOL_HPP_
#define SRC_COMMON_THREAD_POOL_HPP_

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace Algorithm {

class ThreadPool {
 public:
  explicit ThreadPool(int num_threads) : stop_(false) {
    for (int n = 0; n < num_threads; ++n) {
      workers_.emplace_back([this]() {
        for (;;) {
          std::unique_lock<std::mutex> lock{this->lock_};
          this->cond_.wait(
              lock, [this]() { return !this->tasks_.empty() || this->stop_; });
          if (this->tasks_.empty() && this->stop_) return;
          auto task = std::move(this->tasks_.front());
          this->tasks_.pop();
          lock.unlock();
          task();
        }
      });
    }
  }

  ~ThreadPool() {
    std::unique_lock<std::mutex> lock{lock_};
    stop_ = true;
    lock.unlock();

    cond_.notify_all();

    for (auto& worker : workers_) {
      worker.join();
    }
  }

  template <typename F, typename... Args>
  auto enqueue(F&& f, Args&&... args)
      -> std::future<typename std::result_of<F(Args...)>::type> {
    auto task = std::make_shared<
        std::packaged_task<typename std::result_of<F(Args...)>::type()>>(
        std::bind(std::forward<F>(f), std::forward<Args>(args)...));

    auto res = task->get_future();

    std::unique_lock<std::mutex> lock{lock_};
    if (stop_) {
      throw std::runtime_error("enqueue on stopped ThreadPool");
    }
    tasks_.emplace([task]() { (*task)(); });
    lock.unlock();

    cond_.notify_one();

    return res;
  }

  size_t size() const { return workers_.size(); }

  bool empty() const { return workers_.empty(); }

 private:
  std::vector<std::thread> workers_;
  std::queue<std::function<void()>> tasks_;

  std::mutex lock_;
  std::condition_variable cond_;
  std::atomic<bool> stop_;
};

}  // namespace Algorithm

#endif  // SRC_COMMON_THREAD_POOL_HPP_
