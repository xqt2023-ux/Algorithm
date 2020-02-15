#ifndef SRC_COMMON_COMMON_HPP
#define SRC_COMMON_COMMON_HPP

#define ALGORITHM_STRINGIFY_IMPL(s) #s
#define ALGORITHM_STRINGIFY(s) ALGORITHM_STRINGIFY_IMPL(s)

#define ALGORITHM_CONCATENATE_IMPL(s1, s2) s1##s2
#define ALGORITHM_CONCATENATE(s1, s2) ALGORITHM_CONCATENATE_IMPL(s1, s2)

#ifdef __COUNTER__
#define ALGORITHM_ANONYMOUS_VARIABLE(s) ALGORITHM_CONCATENATE(s, __COUNTER__)
#else
#define ALGORITHM_ANONYMOUS_VARIABLE(s) ALGORITHM_CONCATENATE(s, __LINE__)
#endif

namespace Algorithm {

#define DISABLE_COPY_AND_ASSIGN(classname) \
 private:                                  \
  classname(const classname &) = delete;   \
  classname &operator=(const classname &) = delete

#define DECLARE_MODULE_RUN_FUNCTION(...) void Run(__VA_ARGS__)

#define DEFINE_MODULE_RUN_FUNCTION(M, ...)         \
  template void ModuleHandle<M>::Run(__VA_ARGS__); \
  void M::Run(__VA_ARGS__)

#define INSTANTIATE_MODULE(M)                                             \
  template <>                                                             \
  ModuleHandle<M>::ModuleHandle(const tron::MetaNetParam &meta_net_param, \
                                const Argument &arguments) {              \
    impl_ = std::make_shared<M>(meta_net_param, arguments);               \
  }                                                                       \
  template <>                                                             \
  template <typename... Args>                                             \
  void ModuleHandle<M>::Run(Args &&... args) {                            \
    impl_->Run(std::forward<Args>(args)...);                              \
  }

}  // namespace Algorithm

#endif  // SRC_COMMON_COMMON_HPP
