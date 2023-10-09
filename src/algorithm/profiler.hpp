#ifndef SRC_ALGORITHM_PROFILER_HPP_
#define SRC_ALGORITHM_PROFILER_HPP_

#include "algorithm/algorithm.hpp"

namespace Algorithm {

class Profiler : public IProfiler {
 public:
  explicit Profiler(bool enable = true) : enable_(enable) {}

  bool is_enable() const { return enable_; }

  void tic(const std::string& profile_name) override {
    if (!enable_) return;
    if (timers_.count(profile_name) > 0) {
      timers_.at(profile_name).start();
    } else {
      timers_[profile_name] = Timer();
    }
  }

  void toc(const std::string& profile_name) override {
    if (!enable_) return;
    assert(timers_.count(profile_name));
    auto time_cost = timers_.at(profile_name).get_millisecond();
    if (stats_.count(profile_name) > 0) {
      auto& state = stats_.at(profile_name);
      state.first++;
      state.second += time_cost;
    } else {
      stats_[profile_name] = std::make_pair(1, time_cost);
    }
  }

  std::string get_stats_str() const {
    std::stringstream ss;
    for (const auto& state : stats_) {
      auto sum_count = state.second.first;
      auto sum_cost = state.second.second;
      ss << state.first << ": " << sum_cost << " / " << sum_count << " = " << sum_cost / sum_count
         << " ms; ";
    }
    return ss.str();
  }

  void merge(const Profiler& profiler) {
    for (const auto& state : profiler.stats_) {
      if (stats_.count(state.first) > 0) {
        auto& stat = stats_.at(state.first);
        stat.first += state.second.first;
        stat.second += state.second.second;
      } else {
        stats_[state.first] = state.second;
      }
    }
  }

 private:
  bool enable_ = true;
  std::map<std::string, Timer> timers_;
  std::map<std::string, std::pair<unsigned int, double>> stats_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PROFILER_HPP_
