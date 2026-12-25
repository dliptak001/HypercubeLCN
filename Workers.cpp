// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Workers.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>

namespace lcn {

namespace {

/// One entry per fast core. Left empty when the cores are all alike, when
/// the system cannot say, and on anything but Windows.
void FindFastCores([[maybe_unused]] std::vector<uint64_t>& masks,
                   [[maybe_unused]] std::vector<uint16_t>& groups)
{
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0)
        return;
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len))
        return;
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
        return;
    each([&](const PROCESSOR_RELATIONSHIP& core) {
        if (static_cast<int>(core.EfficiencyClass) == best && core.GroupCount > 0)
        {
            masks.push_back(static_cast<uint64_t>(core.GroupMask[0].Mask));
            groups.push_back(static_cast<uint16_t>(core.GroupMask[0].Group));
        }
    });
#endif
}

/// Keeps the calling thread on the given processors while it exists, and
/// then puts the thread back as it was. A mask of 0 does nothing.
class Pin
{
public:
    explicit Pin([[maybe_unused]] uint64_t mask, [[maybe_unused]] uint16_t group)
    {
#ifdef _WIN32
        if (mask == 0)
            return;
        GROUP_AFFINITY ga{};
        ga.Mask = static_cast<KAFFINITY>(mask);
        ga.Group = group;
        held_ = SetThreadGroupAffinity(GetCurrentThread(), &ga, &before_) != 0;
#endif
    }
    ~Pin()
    {
#ifdef _WIN32
        if (held_)
            SetThreadGroupAffinity(GetCurrentThread(), &before_, nullptr);
#endif
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;

    /// False if the system refused, or there was nothing to do.
    [[nodiscard]] bool Held() const { return held_; }

private:
    bool held_ = false;
#ifdef _WIN32
    GROUP_AFFINITY before_{};
#endif
};

/// Tell the processor that this is a waiting loop.
inline void Pause()
{
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ __volatile__("yield");
#endif
}

/// Check @p ready in a loop for a short while. True once it holds.
template <class Ready>
bool Watch(const Ready& ready)
{
    for (int spins = 0; spins < 2000; ++spins)
    {
        if (ready())
            return true;
        Pause();
    }
    return false;
}

} // namespace

size_t Workers::DefaultCount()
{
    return std::max<size_t>(1, std::thread::hardware_concurrency() / 2);
}

Workers::Workers(size_t threads, bool pin) : size_(std::max<size_t>(1, threads))
{
    if (pin)
    {
        FindFastCores(fast_mask_, fast_group_);
        // Pin all of the threads or none: one thread left on a slow core
        // holds up all the others.
        if (fast_mask_.size() < size_)
            fast_mask_.clear();
    }
    fast_mask_.resize(size_, 0);
    fast_group_.resize(size_, 0);
    pinned_ = Pin(fast_mask_[0], fast_group_[0]).Held() ? 1 : 0;
    starting_ = size_ - 1;
    threads_.reserve(size_ - 1);
    try
    {
        for (size_t i = 1; i < size_; ++i)
            threads_.emplace_back([this, i] { Loop(i); });
    }
    catch (...)
    {
        Stop(); // the system would not start them all: end those that run
        throw;
    }
    // wait until every thread has tried to pin itself, so that Pinned()
    // is settled when the constructor returns
    std::unique_lock lock(mu_);
    done_.wait(lock, [this] { return starting_ == 0; });
}

Workers::~Workers()
{
    Stop();
}

void Workers::Stop()
{
    {
        std::lock_guard lock(mu_);
        stop_ = true;
    }
    work_.notify_all();
    for (std::thread& t : threads_)
        t.join();
}

void Workers::Run(const std::function<void(size_t)>& fn)
{
    const Pin pin(fast_mask_[0], fast_group_[0]);
    if (threads_.empty())
    {
        fn(0);
        return;
    }
    fn_ = &fn;
    std::fegetenv(&fenv_);
    pending_.store(size_ - 1, std::memory_order_relaxed);
    {
        std::lock_guard lock(mu_);
        round_.fetch_add(1, std::memory_order_release); // publishes the rest
    }
    work_.notify_all();
    fn(0);
    const auto finished = [this] {
        return pending_.load(std::memory_order_acquire) == 0;
    };
    if (!Watch(finished))
    {
        std::unique_lock lock(mu_);
        done_.wait(lock, finished);
    }
}

void Workers::Loop(size_t index)
{
    const Pin pin(fast_mask_[index], fast_group_[index]);
    {
        std::lock_guard lock(mu_);
        if (pin.Held())
            ++pinned_;
        --starting_;
    }
    done_.notify_one();

    uint64_t seen = 0;
    const auto called = [this, &seen] {
        return stop_.load(std::memory_order_acquire)
            || round_.load(std::memory_order_acquire) != seen;
    };
    for (;;)
    {
        if (!Watch(called))
        {
            std::unique_lock lock(mu_);
            work_.wait(lock, called);
        }
        if (stop_.load(std::memory_order_acquire))
            return;
        ++seen; // a round starts only when every thread is done with the last
        std::fesetenv(&fenv_);
        (*fn_)(index);
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            {
                std::lock_guard lock(mu_);
            }
            done_.notify_one();
        }
    }
}

void Barrier::Wait(size_t turn)
{
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == threads_ * turn)
    {
        passed_.store(turn, std::memory_order_release);
        return;
    }
    for (int spins = 0; passed_.load(std::memory_order_acquire) < turn; ++spins)
    {
        if (spins < 4000)
            Pause();
        else
            std::this_thread::yield();
    }
}

} // namespace lcn
