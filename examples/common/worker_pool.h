// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

// Persistent worker pool for the examples: T long-lived threads woken per
// Run() call, so a training loop can dispatch tens of thousands of small
// parallel regions (one per batch) without spawning threads each time.
// Example-only helper — the SDK surface (Core / Training) stays single-
// threaded; data-parallelism is composed outside it.
//
// On Windows, on a processor that mixes fast and slow cores, each worker
// is pinned to a fast core of its own. Left to the scheduler, some of the
// threads land on slow cores in some runs, and the same training job then
// takes up to a quarter longer. Elsewhere the threads are not pinned.

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace lcn_ex {

namespace detail {

/// Where one thread may run: a set of logical processors in one group.
struct CoreSlot
{
    uint64_t mask = 0;
    uint16_t group = 0;
};

/// One slot per fast core, each covering that core's logical processors.
/// Empty when the cores are all alike, when the system cannot say, and
/// on anything but Windows.
inline std::vector<CoreSlot> FastCores()
{
    std::vector<CoreSlot> fast;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0)
        return fast;
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len))
        return fast;
    // Each record is one core. A higher efficiency class is a faster core.
    const auto each = [&](const auto& visit) {
        for (DWORD off = 0; off < len;)
        {
            const auto* rec =
                reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                    buf.data() + off);
            if (rec->Size == 0)
                break;
            if (rec->Relationship == RelationProcessorCore)
                visit(rec->Processor);
            off += rec->Size;
        }
    };
    int best = -1;
    int worst = 256;
    each([&](const PROCESSOR_RELATIONSHIP& core) {
        best = std::max(best, static_cast<int>(core.EfficiencyClass));
        worst = std::min(worst, static_cast<int>(core.EfficiencyClass));
    });
    if (best == worst)
        return fast;
    each([&](const PROCESSOR_RELATIONSHIP& core) {
        if (static_cast<int>(core.EfficiencyClass) == best && core.GroupCount > 0)
            fast.push_back({static_cast<uint64_t>(core.GroupMask[0].Mask),
                            static_cast<uint16_t>(core.GroupMask[0].Group)});
    });
#endif
    return fast;
}

/// Restrict the calling thread to @p slot. False if the system refused.
inline bool PinThisThread(const CoreSlot& slot)
{
#ifdef _WIN32
    GROUP_AFFINITY ga{};
    ga.Mask = static_cast<KAFFINITY>(slot.mask);
    ga.Group = slot.group;
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
#else
    (void)slot;
    return false;
#endif
}

} // namespace detail

/// @brief T persistent threads; Run(fn) calls fn(worker_index) on every
/// worker concurrently and blocks until all return.
///
/// Run() is not reentrant and must be called from one thread at a time;
/// calling it from inside fn deadlocks. If any fn throws, the other
/// workers still finish the round, and the first exception is rethrown
/// from Run() afterwards.
///
/// Where the processor has fast and slow cores (Windows only), worker i
/// is pinned to fast core i, provided there is a fast core for every
/// worker. @ref Pinned says how many workers were pinned.
class WorkerPool
{
public:
    /// @p threads 0 = half the logical CPUs (~physical cores on SMT
    /// machines), floored at 1.
    explicit WorkerPool(size_t threads = 0)
    {
        if (threads == 0)
        {
            threads = std::thread::hardware_concurrency() / 2;
            if (threads == 0)
                threads = 1;
        }
        // Pin all of the workers or none: a mix of pinned and free
        // threads would bring the uneven run times back.
        fast_ = detail::FastCores();
        if (fast_.size() < threads)
            fast_.clear();
        workers_.reserve(threads);
        for (size_t i = 0; i < threads; ++i)
            workers_.emplace_back([this, i] { WorkerLoop(i); });
        // wait until every worker has tried to pin itself, so Pinned()
        // is settled when the constructor returns
        std::unique_lock lock(mu_);
        cv_done_.wait(lock, [this, threads] { return started_ == threads; });
    }

    ~WorkerPool()
    {
        {
            std::lock_guard lock(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_)
            t.join();
    }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    /// Number of worker threads; Run passes worker indices 0 .. Size()-1.
    [[nodiscard]] size_t Size() const { return workers_.size(); }

    /// Number of workers pinned to a fast core of their own: Size() or 0,
    /// unless the system refused some of them.
    [[nodiscard]] size_t Pinned() const { return pinned_; }

    /// Run @p fn(worker_index) on every worker; blocks until all return.
    void Run(const std::function<void(size_t)>& fn)
    {
        std::unique_lock lock(mu_);
        fn_ = &fn;
        pending_ = workers_.size();
        first_error_ = nullptr;
        ++generation_;
        cv_work_.notify_all();
        cv_done_.wait(lock, [this] { return pending_ == 0; });
        fn_ = nullptr;
        if (first_error_)
            std::rethrow_exception(first_error_);
    }

private:
    void WorkerLoop(size_t index)
    {
        const bool pinned =
            index < fast_.size() && detail::PinThisThread(fast_[index]);
        {
            std::lock_guard lock(mu_);
            if (pinned)
                ++pinned_;
            ++started_;
        }
        cv_done_.notify_one();

        uint64_t seen = 0;
        for (;;)
        {
            const std::function<void(size_t)>* fn = nullptr;
            {
                std::unique_lock lock(mu_);
                cv_work_.wait(lock, [this, seen] {
                    return stop_ || generation_ != seen;
                });
                if (stop_)
                    return;
                seen = generation_;
                fn = fn_;
            }
            std::exception_ptr err;
            try
            {
                (*fn)(index);
            }
            catch (...)
            {
                err = std::current_exception();
            }
            {
                std::lock_guard lock(mu_);
                if (err && !first_error_)
                    first_error_ = err;
                if (--pending_ == 0)
                    cv_done_.notify_one();
            }
        }
    }

    std::vector<detail::CoreSlot> fast_; // fixed before the workers start
    std::vector<std::thread> workers_;
    std::mutex mu_;                     // guards everything below
    std::condition_variable cv_work_;   // a new round, or stop
    std::condition_variable cv_done_;   // pending_ reached 0
    const std::function<void(size_t)>* fn_ = nullptr; // this round's work
    std::exception_ptr first_error_;    // first throw of this round
    uint64_t generation_ = 0;           // round counter; workers wake on change
    size_t pending_ = 0;                // workers still running this round
    size_t started_ = 0;                // workers past their start-up
    size_t pinned_ = 0;                 // workers pinned to a fast core
    bool stop_ = false;                 // set by the destructor
};

} // namespace lcn_ex
