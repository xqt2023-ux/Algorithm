#ifndef SRC_ALGORITHM_PROFILER_HPP_
#define SRC_ALGORITHM_PROFILER_HPP_

#include "algorithm/algorithm.hpp"

#include "common/util.hpp"

namespace Algorithm {

class Profiler : public IProfiler {
 public:
  explicit Profiler(bool enable = true, int slide_size = 0)
      : enable_(enable), slide_size_(slide_size) {}

  bool enable() const { return enable_; }
  int slide_size() const { return slide_size_; }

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
    if (slide_size_ > 0) {
      auto& state = stats_slide_[profile_name];
      state.push_back(time_cost);
      while (state.size() > slide_size_) {
        state.pop_front();
      }
    } else {
      if (stats_sum_.count(profile_name) > 0) {
        auto& state = stats_sum_.at(profile_name);
        state.first++;
        state.second += time_cost;
      } else {
        stats_sum_[profile_name] = std::make_pair(1, time_cost);
      }
    }
  }

  std::string get_stats_str() const {
    std::stringstream ss;
    if (slide_size_ > 0) {
      for (const auto& state : stats_slide_) {
        auto sum_count = state.second.size();
        double sum_cost = 0;
        for (const auto& val : state.second) {
          sum_cost += val;
        }
        ss << state.first << ": " << sum_cost << " / " << sum_count << " = " << sum_cost / sum_count
           << " ms; ";
      }
    } else {
      for (const auto& state : stats_sum_) {
        auto sum_count = state.second.first;
        auto sum_cost = state.second.second;
        ss << state.first << ": " << sum_cost << " / " << sum_count << " = " << sum_cost / sum_count
           << " ms; ";
      }
    }
    return ss.str();
  }

  void merge(const Profiler& profiler) {
    for (const auto& state : profiler.stats_slide_) {
      if (stats_slide_.count(state.first) > 0) {
        auto& stat = stats_slide_.at(state.first);
        stat.insert(stat.end(), state.second.begin(), state.second.end());
        while (stat.size() > slide_size_) {
          stat.pop_front();
        }
      } else {
        stats_slide_[state.first] = state.second;
      }
    }
    for (const auto& state : profiler.stats_sum_) {
      if (stats_sum_.count(state.first) > 0) {
        auto& stat = stats_sum_.at(state.first);
        stat.first += state.second.first;
        stat.second += state.second.second;
      } else {
        stats_sum_[state.first] = state.second;
      }
    }
  }

 private:
  bool enable_;
  int slide_size_;
  std::map<std::string, Timer> timers_;
  std::map<std::string, std::list<double>> stats_slide_;
  std::map<std::string, std::pair<unsigned int, double>> stats_sum_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_PROFILER_HPP_
