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

#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace diffusion_planner::adapter
{

/// Run fn(i) for i in [0, count) on up to `threads` threads: worker k takes k, k + workers, ...
/// The first exception in index order is rethrown, as a sequential loop would raise it. If a
/// worker cannot be started, the workers already started are joined and that error is rethrown.
template <typename Thread = std::thread, typename Fn>
void parallel_for(const size_t count, const size_t threads, const Fn & fn)
{
  std::vector<std::exception_ptr> errors(count);
  const auto workers = std::max<size_t>(std::min(threads, count), 1);
  const auto run = [&](const size_t first) {
    for (auto i = first; i < count; i += workers) {
      try {
        fn(i);
      } catch (...) {
        errors[i] = std::current_exception();
      }
    }
  };
  std::vector<Thread> pool;
  pool.reserve(workers - 1);
  try {
    for (size_t k = 1; k < workers; ++k) {
      pool.emplace_back(run, k);
    }
  } catch (...) {
    for (auto & worker : pool) {
      worker.join();
    }
    throw;
  }
  run(0);
  for (auto & worker : pool) {
    worker.join();
  }
  for (const auto & error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

}  // namespace diffusion_planner::adapter
