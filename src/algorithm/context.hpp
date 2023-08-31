#ifndef SRC_ALGORITHM_CONTEXT_HPP_
#define SRC_ALGORITHM_CONTEXT_HPP_

#include "algorithm.hpp"
#include "allocator.hpp"

#include "common/registry.hpp"

namespace Algorithm {

class IContext {
 public:
  virtual ~IContext() = default;

  virtual IAllocator* allocator() const = 0;

  virtual int device_id() const = 0;

  virtual void switch_device() = 0;
  virtual void synchronize() = 0;

  virtual void* stream() const { return nullptr; }
};

std::shared_ptr<IContext> CreateContext(const std::string& context_type, const Argument& argument);

ALGORITHM_DECLARE_REGISTRY(ContextRegistry, IContext, const Argument&);

#define REGISTER_CONTEXT(name, ...) ALGORITHM_REGISTER_CLASS(ContextRegistry, name, __VA_ARGS__)

#define REGISTER_SHELL_CONTEXT(shell, internal)                              \
  class shell##Context : public IContext {                                   \
   public:                                                                   \
    explicit shell##Context(const Argument& argument) {                      \
      context_ = CreateContext(#internal, argument);                         \
    }                                                                        \
    IAllocator* allocator() const override { return context_->allocator(); } \
    int device_id() const override { return context_->device_id(); }         \
    void switch_device() override { context_->switch_device(); }             \
    void synchronize() override { context_->synchronize(); }                 \
    void* stream() const override { context_->stream(); }                    \
                                                                             \
   private:                                                                  \
    std::shared_ptr<IContext> context_ = nullptr;                            \
  };                                                                         \
  REGISTER_CONTEXT(shell, shell##Context)

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_CONTEXT_HPP_
