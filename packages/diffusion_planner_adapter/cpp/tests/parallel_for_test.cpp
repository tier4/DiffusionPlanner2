// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "diffusion_planner_adapter/parallel_for.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace
{

std::atomic<int> started{0};
int start_limit = 0;

/// A std::thread that fails to start, as at a process thread limit, once start_limit have started.
class LimitedThread
{
public:
  template <typename Fn, typename... Args>
  explicit LimitedThread(Fn && fn, Args &&... args)
  {
    if (started.fetch_add(1) >= start_limit) {
      throw std::system_error(EAGAIN, std::generic_category(), "thread limit");
    }
    thread_ = std::thread(std::forward<Fn>(fn), std::forward<Args>(args)...);
  }

  void join() { thread_.join(); }

private:
  std::thread thread_;
};

TEST(ParallelFor, RunsEveryIndexOnceOnAnyThreadCount)
{
  for (const size_t threads : {1, 3, 8, 32}) {
    std::vector<std::atomic<int>> calls(17);
    parallel_for(calls.size(), threads, [&](const size_t i) { ++calls[i]; });
    for (const auto & count : calls) {
      EXPECT_EQ(count.load(), 1);
    }
  }
}

TEST(ParallelFor, RethrowsTheFirstErrorInIndexOrder)
{
  const auto fail = [](const size_t i) {
    if (i == 5 || i == 2) {
      throw std::runtime_error(std::to_string(i));
    }
  };
  try {
    parallel_for(8, 4, fail);
    FAIL() << "parallel_for did not rethrow";
  } catch (const std::runtime_error & error) {
    EXPECT_STREQ(error.what(), "2");
  }
}

TEST(ParallelFor, JoinsStartedWorkersWhenALaterWorkerCannotStart)
{
  started = 0;
  start_limit = 2;
  // Without the join, destroying the two started workers would call std::terminate.
  EXPECT_THROW(parallel_for<LimitedThread>(64, 8, [](const size_t) {}), std::system_error);
  EXPECT_EQ(started.load(), 3);
}

}  // namespace
}  // namespace diffusion_planner::adapter
