// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lcn {

/// @brief The threads one Core runs on. Internal to the library.
///
/// The thread that calls @ref Run is one of them and does a share of the
/// work itself. The others live as long as the object, so a training loop
/// can start many thousands of short pieces of work without creating a
/// thread for each. After a piece of work they watch for the next one for a
/// small fraction of a millisecond, and then go to sleep: waking a sleeping
/// thread can take as long as a step on a small cube.
class Workers
{
public:
    /// @p threads counts the calling thread and is at least 1.
    ///
    /// @p pin: on Windows, on a processor that mixes fast and slow cores,
    /// tie thread i to fast core i, provided there is a fast core for every
    /// thread. The calling thread is tied to core 0 during a Run and then
    /// put back as it was. Left to the scheduler, some threads land on slow
    /// cores in some runs, and all the others then wait for them. No effect
    /// elsewhere.
    Workers(size_t threads, bool pin);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;

    /// Number of threads that Run uses.
    [[nodiscard]] size_t Size() const { return size_; }
    /// How many of them are tied to a fast core of their own.
    [[nodiscard]] size_t Pinned() const { return pinned_; }

    /// Call @p fn(i) for i = 0 .. Size() - 1, each on its own thread, the
    /// caller's included, and return when all have finished. The others take
    /// on the caller's floating-point settings, so results do not depend on
    /// which thread did what. @p fn must not throw and must not call Run.
    void Run(const std::function<void(size_t)>& fn);

    /// Half the logical processors (about the number of cores where each
    /// core has two), at least 1.
    [[nodiscard]] static size_t DefaultCount();

private:
    void Loop(size_t index);
    void Stop();

    size_t size_;
    std::vector<uint64_t> fast_mask_;   // one per fast core: its logical processors
    std::vector<uint16_t> fast_group_;  // and their processor group
    std::vector<std::thread> threads_;
    const std::function<void(size_t)>* fn_ = nullptr; // this round's work
    std::fenv_t fenv_{};                // and the caller's settings for it
    alignas(64) std::atomic<uint64_t> round_{0};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<size_t> pending_{0}; // others still busy this round
    // For the sleepers. A change that they wait for is made, or followed by
    // a turn at the lock, before they are notified, so none is missed.
    std::mutex mu_;
    std::condition_variable work_;      // a new round, or stop
    std::condition_variable done_;      // pending_ or starting_ reached 0
    size_t starting_ = 0;               // threads not yet past their start-up
    size_t pinned_ = 0;
};

/// @brief Where the threads of one Run wait for each other. Internal to the
/// library.
///
/// The waits are far shorter than putting a thread to sleep and waking it,
/// so a waiting thread checks in a loop. After a while it lets other
/// threads run instead, in case there are more threads than processors.
class Barrier
{
public:
    explicit Barrier(size_t threads) : threads_(threads) {}

    /// Return once every thread has made its call number @p turn. Each
    /// thread counts its own calls, from 1.
    void Wait(size_t turn);

private:
    size_t threads_;
    alignas(64) std::atomic<size_t> arrived_{0};
    alignas(64) std::atomic<size_t> passed_{0};
};

} // namespace lcn
