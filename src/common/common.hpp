#ifndef SRC_COMMON_COMMON_HPP_
#define SRC_COMMON_COMMON_HPP_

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

template <typename T, typename U, T U::*M>
struct Tunnel {
  friend T& GetMember(U& u) { return u.*M; }
};

#define INSTANTIATE_GET_MEMBER(T, U, M) \
  T& GetMember(U&);                     \
  template struct Tunnel<T, U, &U::M>;

#define DISABLE_COPY_AND_ASSIGN(classname) \
 private:                                  \
  classname(const classname&) = delete;    \
  classname& operator=(const classname&) = delete

}  // namespace Algorithm

#endif  // SRC_COMMON_COMMON_HPP_
