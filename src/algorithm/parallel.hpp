#ifndef SRC_ALGORITHM_PARALLEL_HPP_
#define SRC_ALGORITHM_PARALLEL_HPP_

#include <functional>
#include <memory>
#include <string>

namespace Algorithm {

class IParallel {
 public:
  virtual ~IParallel() = default;

  virtual void Run(int begin, int end, int step,
                   const std::function<void(int)>& func) = 0;
};

std::shared_ptr<IParallel> CreateParallel(const std::string& parallel_type,
                                          int num_threads);

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PARALLEL_HPP_
