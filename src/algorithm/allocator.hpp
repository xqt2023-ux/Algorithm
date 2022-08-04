#ifndef SRC_ALGORITHM_ALLOCATOR_HPP_
#define SRC_ALGORITHM_ALLOCATOR_HPP_

#include "algorithm.hpp"

#include "common/log.hpp"

#include <list>
#include <map>
#include <memory>
#include <mutex>

namespace Algorithm {

enum class DataLocation { kHost, kDevice };

class IMemoryPool {
 public:
  virtual ~IMemoryPool() = default;

  virtual void* malloc(size_t size) = 0;

  virtual void free(void* ptr) = 0;
};

template <void* (*malloc_func)(size_t), void (*free_func)(void*)>
class MemoryPool : public IMemoryPool {
 public:
  ~MemoryPool() override {
    std::unique_lock<std::mutex> lock{lock_};

    for (auto& item : free_map_) {
      for (auto& ptr : item.second) {
        free_func(ptr);
      }
    }

    for (auto& item : used_map_) {
      for (auto& ptr : item.second) {
        free_func(ptr);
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

    if (free_map_.count(size)) {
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
  }

 private:
  void* try_malloc(size_t size) {
    try {
      return malloc_func(size);
    } catch (const std::exception& e) {
      info();
      throw e;
    }
  }

  void info() {
    for (auto& item : free_map_) {
      LOG(INFO) << "block memory size: " << item.first
                << ", free block count: " << item.second.size();
    }
    for (auto& item : used_map_) {
      LOG(INFO) << "block memory size: " << item.first
                << ", used block count: " << item.second.size();
    }
  }

  std::mutex lock_;

  std::map<size_t, std::list<void*>> free_map_;
  std::map<size_t, std::list<void*>> used_map_;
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
