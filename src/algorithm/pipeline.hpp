#ifndef SRC_ALGORITHM_PIPELINE_HPP_
#define SRC_ALGORITHM_PIPELINE_HPP_

#include "algorithm.hpp"

#include "common/thread_pool.hpp"
#include "common/util.hpp"

namespace Algorithm {

class IPipeLine {
 public:
  virtual ~IPipeLine() = default;

  virtual std::string Name() const = 0;

  virtual int NumInput() const = 0;
  virtual int NumOutput() const = 0;

  virtual void Run(const std::vector<const void*>& inputs,
                   std::vector<void*>& outputs,
                   std::shared_ptr<Profiler> profiler) = 0;

  virtual bool CanRunAsync() const;

  void CreateThreadPool(int num_threads);
  void RunAsync(const std::vector<const void*>& inputs,
                std::vector<void*>& outputs);
  void Sync();

 private:
  std::shared_ptr<ThreadPool> thread_pool_ = nullptr;
  std::vector<std::future<void>> futures_;
};

class CommonPipeLine : public IPipeLine {
 public:
  CommonPipeLine(int channel, int height, int width, int flag = 1,
                 bool resize_with_ratio = false) {
    channel_ = channel;
    height_ = height;
    width_ = width;
    flag_ = flag;
    resize_with_ratio_ = resize_with_ratio;
  }

  std::string Name() const override { return "CommonPipeLine"; };

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*>& inputs, std::vector<void*>& outputs,
           std::shared_ptr<Profiler> profiler) override;

 private:
  int channel_, height_, width_, flag_;
  bool resize_with_ratio_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PIPELINE_HPP_
