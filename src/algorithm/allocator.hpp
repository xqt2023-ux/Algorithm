#ifndef SRC_ALGORITHM_ALLOCATOR_HPP_
#define SRC_ALGORITHM_ALLOCATOR_HPP_

#include "algorithm.hpp"

#include "common/log.hpp"

#include <chrono>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>

namespace Algorithm {

enum class DataLocation { kHost, kDevice };

class IMemoryPool {
 public:
  virtual ~IMemoryPool() = default;

  virtual void* malloc(size_t size) = 0;

  virtual void free(void* ptr) = 0;
};

class MemoryPool : public IMemoryPool {
 public:
  using MallocFunc = std::function<void*(size_t)>;
  using FreeFunc = std::function<void(void*)>;

  MemoryPool(MallocFunc malloc_func, FreeFunc free_func)
      : malloc_func_(std::move(malloc_func)), free_func_(std::move(free_func)) {}

  ~MemoryPool() override {
    std::unique_lock<std::mutex> lock{lock_};

    for (auto& item : free_map_) {
      for (auto& ptr : item.second) {
        free_func_(ptr);
      }
    }

    for (auto& item : used_map_) {
      for (auto& ptr : item.second) {
        free_func_(ptr);
      }
    }
  }

  void* malloc(size_t size) override {
    std::unique_lock<std::mutex> lock{lock_};

    for (const auto& item : free_map_) {
      if (item.first >= size && !item.second.empty()) {
        size = item.first;
        break;
      }
    }

    if (free_map_.count(size) > 0) {
      auto& free_list = free_map_[size];
      if (free_list.empty()) {
        auto* ptr = try_malloc(size);
        if (ptr != nullptr) {
          used_map_[size].push_back(ptr);
        }
        return ptr;
      } else {
        auto* ptr = free_list.back();
        free_list.pop_back();
        used_map_[size].push_back(ptr);
        return ptr;
      }
    } else {
      auto* ptr = try_malloc(size);
      if (ptr != nullptr) {
        used_map_[size].push_back(ptr);
      }
      return ptr;
    }
  }

  void free(void* ptr) override {
    if (ptr == nullptr) {
      return;
    }

    std::unique_lock<std::mutex> lock{lock_};

    bool freed = false;
    for (auto& item : used_map_) {
      auto& used_list = item.second;
      auto it = used_list.begin();
      while (it != used_list.end() && *it != ptr) {
        it++;
      }
      if (it != used_list.end()) {
        used_list.erase(it);
        free_map_[item.first].push_back(ptr);
        freed = true;
        break;
      }
    }
    CHECK(freed) << "memory is not allocated from memory pool";

    shrink_memory(5, 3, 0.25);
  }

 private:
  void* try_malloc(size_t size) {
    try {
      return malloc_func_(size);
    } catch (const std::exception& e) {
      info();
      throw e;
    }
  }

  void shrink_memory(float shrink_period, size_t free_min_size, float free_ratio) {
    if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now() -
                                                         last_shrink_time_)
            .count() > shrink_period) {
      for (auto& item : free_map_) {
        if (used_map_.count(item.first) > 0) {
          free_min_size = std::max(free_min_size,
                                   static_cast<size_t>(used_map_[item.first].size() * free_ratio));
        }
        while (item.second.size() > free_min_size) {
          free_func_(item.second.back());
          item.second.pop_back();
        }
      }
      last_shrink_time_ = std::chrono::system_clock::now();
    }
  }

  void info() {
    std::set<size_t> sizes;
    for (const auto& item : free_map_) {
      sizes.insert(item.first);
    }
    for (const auto& item : used_map_) {
      sizes.insert(item.first);
    }
    for (auto size : sizes) {
      auto free_count = free_map_.count(size) > 0 ? free_map_[size].size() : 0;
      auto used_count = used_map_.count(size) > 0 ? used_map_[size].size() : 0;
      LOG(INFO) << "block memory size: " << size << ", free count: " << free_count
                << ", used count: " << used_count;
    }
  }

  std::mutex lock_;

  MallocFunc malloc_func_;
  FreeFunc free_func_;

  std::map<size_t, std::list<void*>> free_map_;
  std::map<size_t, std::list<void*>> used_map_;

  std::chrono::time_point<std::chrono::system_clock> last_shrink_time_ =
      std::chrono::system_clock::now();
};

class IAllocator {
 public:
  virtual ~IAllocator() = default;

  virtual DataLocation data_location() const = 0;

  virtual void* malloc(size_t size) const = 0;

  virtual void read(size_t size, const void* src, void* dst) const = 0;

  virtual void write(size_t size, const void* src, void* dst) const = 0;

  virtual void copy(size_t size, const void* src, void* dst) const = 0;

  virtual void free(void* ptr) const = 0;

  virtual void set_stream(void* stream) = 0;

  virtual std::shared_ptr<IMemoryPool> memory_pool() = 0;
};

enum class DeviceType;

template <DeviceType D>
std::shared_ptr<IAllocator> CreateAllocator(const Argument& argument);

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_ALLOCATOR_HPP_
