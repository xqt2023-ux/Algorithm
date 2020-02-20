#ifndef SRC_ALGORITHM_PIPELINE_HPP
#define SRC_ALGORITHM_PIPELINE_HPP

#include "algorithm.hpp"

namespace Algorithm {

class IPipeLine {
 public:
  virtual ~IPipeLine() = default;

  virtual std::string Name() const = 0;

  virtual int NumInput() const = 0;
  virtual int NumOutput() const = 0;

  virtual void Run(const std::vector<const void *> &inputs,
                   std::vector<void *> &outputs) = 0;
};

class CommonPipeLine : public IPipeLine {
 public:
  CommonPipeLine(int channel, int height, int width, int flag = 1,
                 bool resize_with_ratio = false, bool transpose = false) {
    channel_ = channel;
    height_ = height;
    width_ = width;
    flag_ = flag;
    resize_with_ratio_ = resize_with_ratio;
    transpose_ = transpose;
  }

  std::string Name() const override { return "CommonPipeLine"; };

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void *> &inputs,
           std::vector<void *> &outputs) override;

 private:
  int channel_, height_, width_, flag_;
  bool resize_with_ratio_, transpose_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PIPELINE_HPP
