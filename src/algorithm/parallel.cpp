#include "parallel.hpp"

#include "common/log.hpp"
#include "common/registry.hpp"
#include "common/thread_pool.hpp"
#include "common/util.hpp"

#if defined(USE_OpenMP)
#include "omp.h"
#endif

#if defined(USE_TBB)
#include "tbb/parallel_for.h"
#include "tbb/task_arena.h"
#endif

#include <thread>

namespace Algorithm {

ALGORITHM_DECLARE_REGISTRY(ParallelRegistry, IParallel, int);
ALGORITHM_DEFINE_REGISTRY(ParallelRegistry, IParallel, int);

#define REGISTER_PARALLEL(name, ...) \
  ALGORITHM_REGISTER_CLASS(ParallelRegistry, name, __VA_ARGS__)

std::shared_ptr<IParallel> CreateParallel(const std::string& parallel_type,
                                          int num_threads) {
  auto parallel = std::shared_ptr<IParallel>(
      ParallelRegistry()->Create(parallel_type, num_threads));
  CHECK_NOTNULL(parallel)
      << "Parallel: " << parallel_type
      << " is not registered, currently registered parallels: "
      << Util::format_vector(ParallelRegistry()->Keys(), ", ", "[", "]");

  return parallel;
}

class ThreadPoolParallel : public IParallel {
 public:
  explicit ThreadPoolParallel(int num_threads) {
    int system_thread_num =
        static_cast<int>(std::thread::hardware_concurrency());

    if (num_threads < 0) {
      num_threads = system_thread_num;
    } else if (num_threads < 2) {
      num_threads = 0;
    } else {
      num_threads = std::min(num_threads, system_thread_num);
    }

    thread_pool_ = std::make_shared<ThreadPool>(num_threads);
  }

  void Run(int begin, int end, int step,
           const std::function<void(int)>& func) override {
    if (thread_pool_->empty()) {
      for (int n = begin; n < end; n += step) {
        func(n);
      }
    } else {
      const auto& partitions =
          partitioner(begin, end, step, static_cast<int>(thread_pool_->size()));

      std::vector<std::future<void>> futures;
      futures.reserve(partitions.size());
      for (const auto& partition : partitions) {
        futures.push_back(thread_pool_->enqueue(
            [](const std::vector<int>& partition,
               const std::function<void(int)>& f) {
              for (const auto& n : partition) {
                f(n);
              }
            },
            partition, func));
      }

      try {
        for (auto&& future : futures) {
          future.get();
        }
      } catch (const std::exception& e) {
        LOG(FATAL) << "parallel_for error with " << e.what();
      }
    }
  }

 private:
  static std::vector<std::vector<int>> partitioner(int begin, int end, int step,
                                                   int num_threads) {
    int total_task_count = (end - begin) / step;
    CHECK_GE(total_task_count, 0)
        << "Infinite loop condition with begin: " << begin << " end: " << end
        << " step: " << step;
    std::vector<std::vector<int>> partitions;
    partitions.reserve(num_threads);
    for (size_t thread = 0; begin < end;
         begin += step, thread = (thread + 1) % num_threads) {
      if (thread >= partitions.size()) {
        partitions.emplace_back();
      }
      partitions[thread].push_back(begin);
    }
    return partitions;
  }

  std::shared_ptr<ThreadPool> thread_pool_ = nullptr;
};

REGISTER_PARALLEL(ThreadPool, ThreadPoolParallel);

#if defined(USE_OpenMP)

class OpenMPParallel : public IParallel {
 public:
  explicit OpenMPParallel(int num_threads) {
    int system_thread_num = static_cast<int>(omp_get_max_threads());

    if (num_threads < 0) {
      num_threads_ = system_thread_num;
    } else {
      num_threads_ = std::min(num_threads, system_thread_num);
    }
  }

  void Run(int begin, int end, int step,
           const std::function<void(int)>& func) override {
    omp_set_num_threads(num_threads_);

#pragma omp parallel for
    for (int n = begin; n < end; n += step) {
      func(n);
    }
  }

 private:
  int num_threads_ = 0;
};

REGISTER_PARALLEL(OpenMP, OpenMPParallel);

#endif

#if defined(USE_TBB)

class TBBParallel : public IParallel {
 public:
  explicit TBBParallel(int num_threads) {
    if (num_threads < 0) {
      num_threads = tbb::task_arena::automatic;
    } else if (num_threads < 2) {
      num_threads = 1;
    } else {
      num_threads =
          std::min(num_threads,
                   static_cast<int>(tbb::this_task_arena::max_concurrency()));
    }

    task_arena_ = std::make_shared<tbb::task_arena>(num_threads);
  }

  void Run(int begin, int end, int step,
           const std::function<void(int)>& func) override {
    task_arena_->execute([&] { tbb::parallel_for(begin, end, step, func); });
  }

 private:
  std::shared_ptr<tbb::task_arena> task_arena_ = nullptr;
};

REGISTER_PARALLEL(TBB, TBBParallel);

#endif

}  // namespace Algorithm
