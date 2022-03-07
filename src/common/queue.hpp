#ifndef SRC_COMMON_QUEUE_HPP_
#define SRC_COMMON_QUEUE_HPP_

#include <atomic>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <queue>

namespace Algorithm {

template <typename T>
class Queue {
 public:
  explicit Queue(unsigned int max_size = 0) : interrupt_(false) {
    if (max_size > 0) {
      max_size_ = max_size;
    }
  }

  void push(T item) {
    std::unique_lock<std::mutex> lock{lock_};
    cond_full_.wait(lock,
                    [&]() { return queue_.size() < max_size_ || interrupt_; });
    if (interrupt_) {
      return;
    }
    queue_.push(std::move(item));
    lock.unlock();
    cond_.notify_one();
  }

  T pop() {
    static auto internal_return = T{};
    std::unique_lock<std::mutex> lock{lock_};
    cond_.wait(lock, [&]() { return !queue_.empty() || interrupt_; });
    if (interrupt_) {
      return std::move(internal_return);
    }
    auto item = std::move(queue_.front());
    queue_.pop();
    cond_full_.notify_one();
    return item;
  }

  bool try_pop(T& item) {
    std::unique_lock<std::mutex> lock{lock_};
    if (queue_.empty() || interrupt_) {
      return false;
    }
    item = std::move(queue_.front());
    queue_.pop();
    cond_full_.notify_one();
    return true;
  }

  const T& peek() {
    static auto internal_return = T{};
    std::unique_lock<std::mutex> lock{lock_};
    cond_.wait(lock, [&]() { return !queue_.empty() || interrupt_; });
    if (interrupt_) {
      return std::move(internal_return);
    }
    return queue_.front();
  }

  void cancel_pops() {
    std::unique_lock<std::mutex> lock{lock_};
    interrupt_ = true;
    std::queue<T> empty;
    std::swap(queue_, empty);
    cond_.notify_all();
    cond_full_.notify_all();
  }

  void clear() {
    std::unique_lock<std::mutex> lock{lock_};
    std::queue<T> empty;
    std::swap(queue_, empty);
  }

  size_t size() {
    std::unique_lock<std::mutex> lock{lock_};
    return queue_.size();
  }

  bool empty() {
    std::unique_lock<std::mutex> lock{lock_};
    return queue_.empty();
  }

  bool valid() {
    std::unique_lock<std::mutex> lock{lock_};
    return !interrupt_;
  }

 private:
  std::queue<T> queue_;
  std::mutex lock_;
  std::condition_variable cond_, cond_full_;
  std::atomic<bool> interrupt_;
  unsigned int max_size_ = std::numeric_limits<unsigned int>::max();
};

}  // namespace Algorithm

#endif  // SRC_COMMON_QUEUE_HPP_
