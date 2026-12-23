// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

// Smoke test of the Core and Training public API: construction and
// argument checks, starting weights that are the same on every platform,
// the forward pass and the gradient against a plain double-precision
// version, the loss and the stale-gradient guard, the Adam step alone and
// shared across threads, borrowed weights, a short training run that has
// to learn, the best-weights snapshot, the learning-rate schedule, and
// the Weights / LoadWeights round trip. Every cube is small, so the
// whole run takes well under a second. Registered with CTest; exit code
// 0 when every check passes.

#include "Core.h"
#include "Training.h"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

// Every check prints one line, pass or fail, so the run is its own report.
#define CHECK(cond, ...)                                 \
    do                                                   \
    {                                                    \
        const bool ok_ = static_cast<bool>(cond);        \
        ++g_checks;                                      \
        if (!ok_)                                        \
            ++g_failed;                                  \
        std::printf(ok_ ? "  pass  " : "  FAIL  ");      \
        std::printf(__VA_ARGS__);                        \
        std::printf("\n");                               \
    } while (0)

// True when f throws the exception the API documents.
template <typename F>
bool Throws(F&& f)
{
    try
    {
        f();
    }
    catch (const std::invalid_argument&)
    {
        return true;
    }
    catch (...)
    {
        return false;
    }
    return false;
}

// Non-finite values are made and tested by their bits. This file is
// compiled with the library's flags, and under -ffast-math a compiler
// may fold std::isfinite to true or a comparison with infinity to false.
constexpr float kNaN = std::bit_cast<float>(uint32_t{0x7fc00000u});
constexpr float kInf = std::bit_cast<float>(uint32_t{0x7f800000u});
constexpr float kNegInf = std::bit_cast<float>(uint32_t{0xff800000u});

bool SameBits(float a, float b)
{
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

bool IsFinite(float x)
{
    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
}

bool AllFinite(const std::vector<float>& values)
{
    for (const float x : values)
        if (!IsFinite(x))
            return false;
    return true;
}

// Close enough for single-precision arithmetic that a compiler is free to
// reorder. A wrong index or a missing term is off by far more than this.
bool Near(double got, double want, double rtol = 1e-4, double atol = 1e-5)
{
    return std::fabs(got - want) <= atol + rtol * std::fabs(want);
}

bool AllNear(const std::vector<float>& got, const std::vector<double>& want,
             double rtol = 1e-4, double atol = 1e-5)
{
    if (got.size() != want.size())
        return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (!Near(got[i], want[i], rtol, atol))
            return false;
    return true;
}

// A value in [-1, 1) from 24 bits of one draw: the same on every platform.
float Unit(std::mt19937_64& rng)
{
    const auto k = static_cast<int64_t>(rng() >> 40);
    return static_cast<float>(static_cast<double>(k - (int64_t{1} << 23)) * 0x1p-23);
}

std::vector<float> Field(std::mt19937_64& rng, size_t count)
{
    std::vector<float> out(count);
    for (float& x : out)
        x = Unit(rng);
    return out;
}

// The smallest network the tests use: dim 4, lookback 2, 4 depths.
CoreConfig Small(uint64_t seed = 934791766227647176)
{
    return {.dim = 4, .seed = seed, .gather_span = 2};
}

// ---- Construction ----

void CheckConstruction()
{
    std::printf("construction\n");
    const auto core = Core::Create({.dim = 5, .seed = 99, .z_max = 3, .gather_span = 2});
    CHECK(core->Dim() == 5 && core->N() == 32 && core->ZMax() == 3
              && core->GatherSpan() == 2 && core->Seed() == 99,
          "a dim-5 cube reports its sizes and seed");
    CHECK(core->Weights().size() == (32 * 5 + 1) * 2 * 3,
          "the weight count is (N * dim + 1) * gather_span * z_max");
    CHECK(core->Output() == std::vector<float>(32, 0.f),
          "the output is zeros before the first Forward");
    const CoreConfig back = core->Config();
    CHECK(back.dim == 5 && back.seed == 99 && back.z_max == 3 && back.gather_span == 2,
          "Config returns the settings");

    const auto defaults = Core::Create({.dim = 4});
    CHECK(defaults->ZMax() == 4, "z_max = 0 resolves to dim");
    CHECK(defaults->GatherSpan() == 3, "the default gather_span is 3");
    CHECK(defaults->Config().z_max == 4, "Config returns the resolved z_max");

    CHECK(Throws([] { (void)Core::Create({.dim = 3}); }), "dim 3 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 25}); }), "dim 25 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 4, .gather_span = 1}); }),
          "gather_span 1 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 4, .gather_span = 7}); }),
          "gather_span 7 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 4, .z_max = 1}); }),
          "z_max 1 should throw");

    const auto small = Core::Create(Small());
    const auto bad = [&](const TrainingConfig& cfg) {
        return Throws([&] { Training train(*small, cfg); });
    };
    CHECK(!bad({}), "the default training settings are accepted");
    CHECK(bad({.lr = -1.f}), "a negative lr should throw");
    CHECK(bad({.lr = 0.f}), "lr 0 should throw");
    CHECK(bad({.lr = kNaN}), "a NaN lr should throw");
    CHECK(bad({.lr = kInf}), "an infinite lr should throw");
    CHECK(bad({.lr_min_frac = 2.f}), "lr_min_frac 2 should throw");
    CHECK(bad({.lr_min_frac = kNaN}), "a NaN lr_min_frac should throw");
    CHECK(bad({.lr_decay_epochs = -1}), "a negative lr_decay_epochs should throw");
    CHECK(bad({.beta1 = 1.f}), "beta1 1 should throw");
    CHECK(bad({.beta2 = -0.1f}), "a negative beta2 should throw");
    CHECK(bad({.eps = 0.f}), "eps 0 should throw");
    CHECK(bad({.eps = kInf}), "an infinite eps should throw");
}

// ---- Starting weights ----

// Largest whole number whose square is at most x.
uint64_t WholeRoot(uint64_t x)
{
    auto root = static_cast<uint64_t>(std::sqrt(static_cast<double>(x)));
    while (root * root > x)
        --root;
    while ((root + 1) * (root + 1) <= x)
        ++root;
    return root;
}

// Core's weight draw, written again from its description: the two halves
// of six engine outputs summed and centered in integers, one multiply by
// a scale built from integer steps, then narrowed to float.
bool StartingWeightsMatch(size_t dim, size_t span, uint64_t seed)
{
    const auto core = Core::Create({.dim = dim, .seed = seed, .gather_span = span});
    std::mt19937_64 rng(seed);
    const double sd =
        static_cast<double>(WholeRoot((uint64_t{1} << 62) / (dim * span))) * 0x1p-31;
    const std::vector<float>& w = core->Weights();
    for (const float got : w)
    {
        uint64_t sum = 0;
        for (int draw = 0; draw < 6; ++draw)
        {
            const uint64_t r = rng();
            sum += (r >> 32) + (r & 0xFFFFFFFFu);
        }
        const int64_t centered = static_cast<int64_t>(sum) - 6 * int64_t{0xFFFFFFFF};
        const double unit = static_cast<double>(centered) * 0x1p-32;
        if (!SameBits(got, static_cast<float>(unit * sd)))
            return false;
    }
    return true;
}

void CheckStartingWeights()
{
    std::printf("starting weights\n");
    // The C++ standard gives this value: the 10000th output of a
    // default-seeded std::mt19937_64.
    std::mt19937_64 engine;
    engine.discard(9999);
    CHECK(engine() == 9981545732273789042ULL,
          "std::mt19937_64 gives the standard's check value");
    CHECK(StartingWeightsMatch(4, 2, 7), "dim 4, lookback 2: every weight, bit for bit");
    CHECK(StartingWeightsMatch(5, 3, 934791766227647176),
          "dim 5, lookback 3: every weight, bit for bit");
    CHECK(StartingWeightsMatch(6, 6, ~uint64_t{0}),
          "dim 6, lookback 6: every weight, bit for bit");
}

// ---- Forward ----

void CheckForward()
{
    std::printf("forward\n");
    std::vector<float> ramp(16);
    for (size_t i = 0; i < 16; ++i)
        ramp[i] = -1.f + 2.f * static_cast<float>(i) / 15.f;

    const auto a = Core::Create(Small(7));
    const auto b = Core::Create(Small(7));
    a->Forward(ramp);
    b->Forward(ramp);
    CHECK(a->Output().size() == 16, "the output has N entries");
    CHECK(a->Output() == b->Output(), "the same seed and input give the same output");
    CHECK(AllFinite(a->Output()), "the output is finite");

    const auto c = Core::Create(Small(8));
    c->Forward(ramp);
    CHECK(a->Output() != c->Output(), "another seed gives another output");

    b->Forward(ramp.data());
    CHECK(a->Output() == b->Output(), "the pointer form of Forward gives the same output");

    const std::vector<float> longer(17, 0.f);
    CHECK(Throws([&] { a->Forward(longer); }), "an input of N + 1 values should throw");
    CHECK(Throws([&] { a->Forward(static_cast<const float*>(nullptr)); }),
          "a null input should throw");

    // No tanh confines the output. With every weight 1 and a saturating
    // input, each depth before the last writes tanh(large) = 1, so the
    // last depth sums (dim + 1) * gather_span ones, self-tap included.
    a->LoadWeights(std::vector<float>(a->Weights().size(), 1.f));
    a->Forward(std::vector<float>(16, 100.f));
    bool unbounded = true;
    for (const float y : a->Output())
        unbounded = unbounded && Near(y, 10.0);
    CHECK(unbounded, "the last depth writes its raw sum: 10 at every vertex");
}

// ---- Forward and Backward against a plain version ----

// The forward pass written the plain way in double: out[v] is the sum,
// over every axis and tap, of this vertex's weight times the neighbor's
// value, plus the sum over every tap of the self-tap number times the
// vertex's own value. Fills the whole history stack and returns the last
// slot.
std::vector<double> ReferenceForward(const Core& core, const std::vector<float>& x,
                                     std::vector<double>& s)
{
    const size_t n = core.N(), dim = core.Dim(), span = core.GatherSpan();
    const size_t z_max = core.ZMax();
    const std::vector<float>& w = core.Weights();
    s.assign((z_max + span) * n, 0.0);
    for (size_t v = 0; v < n; ++v)
        s[(span - 1) * n + v] = x[v];
    for (size_t z = 0; z < z_max; ++z)
    {
        for (size_t v = 0; v < n; ++v)
        {
            double sum = 0.0;
            for (size_t axis = 0; axis < dim; ++axis)
                for (size_t k = 0; k < span; ++k)
                    sum += static_cast<double>(w[((z * dim + axis) * span + k) * n + v])
                        * s[(z + k) * n + (v ^ (size_t{1} << axis))];
            for (size_t k = 0; k < span; ++k)
                sum += static_cast<double>(w[z_max * dim * span * n + z * span + k])
                    * s[(z + k) * n + v];
            s[(z + span) * n + v] = (z + 1 < z_max) ? std::tanh(sum) : sum;
        }
    }
    const auto last = s.begin() + static_cast<std::ptrdiff_t>((z_max + span - 1) * n);
    return std::vector<double>(last, s.end());
}

// The weight gradient of half the summed squared error, the plain way in
// double. A short target covers vertices 0 .. target.size() - 1.
std::vector<double> ReferenceGradient(const Core& core, const std::vector<double>& s,
                                      const std::vector<double>& out,
                                      const std::vector<float>& target)
{
    const size_t n = core.N(), dim = core.Dim(), span = core.GatherSpan();
    const size_t z_max = core.ZMax();
    const std::vector<float>& w = core.Weights();
    std::vector<double> dw(w.size(), 0.0), ds(s.size(), 0.0), inc(n);
    for (size_t v = 0; v < target.size(); ++v)
        ds[(z_max + span - 1) * n + v] = out[v] - static_cast<double>(target[v]);
    for (size_t z = z_max; z-- > 0;)
    {
        for (size_t v = 0; v < n; ++v)
        {
            const double y = s[(z + span) * n + v];
            inc[v] = ds[(z + span) * n + v] * ((z + 1 < z_max) ? 1.0 - y * y : 1.0);
        }
        for (size_t axis = 0; axis < dim; ++axis)
        {
            for (size_t k = 0; k < span; ++k)
            {
                const size_t off = ((z * dim + axis) * span + k) * n;
                for (size_t v = 0; v < n; ++v)
                {
                    const size_t u = v ^ (size_t{1} << axis);
                    dw[off + v] += inc[v] * s[(z + k) * n + u];
                    ds[(z + k) * n + u] += inc[v] * static_cast<double>(w[off + v]);
                }
            }
        }
        for (size_t k = 0; k < span; ++k)
        {
            const size_t off = z_max * dim * span * n + z * span + k;
            for (size_t v = 0; v < n; ++v)
            {
                dw[off] += inc[v] * s[(z + k) * n + v];
                ds[(z + k) * n + v] += inc[v] * static_cast<double>(w[off]);
            }
        }
    }
    return dw;
}

void CheckReference()
{
    std::printf("forward and backward against a plain double version\n");
    struct Shape
    {
        size_t dim, z_max, span, width;
    };
    // width below N is a loss on vertices 0 .. width - 1 only
    const Shape shapes[] = {{4, 3, 2, 16}, {5, 5, 4, 32}, {5, 7, 6, 10}, {4, 2, 2, 1}};
    std::mt19937_64 rng(3);
    for (const Shape& sh : shapes)
    {
        const auto core = Core::Create(
            {.dim = sh.dim, .seed = 11, .z_max = sh.z_max, .gather_span = sh.span});
        Training train(*core, {});
        const std::vector<float> x = Field(rng, core->N());
        const std::vector<float> target = Field(rng, sh.width);

        std::vector<double> s;
        const std::vector<double> want = ReferenceForward(*core, x, s);
        core->Forward(x);
        CHECK(AllNear(core->Output(), want), "dim %zu, %zu depths, lookback %zu: output",
              sh.dim, sh.z_max, sh.span);

        double want_loss = 0.0;
        for (size_t v = 0; v < sh.width; ++v)
        {
            const double d = want[v] - static_cast<double>(target[v]);
            want_loss += 0.5 * d * d;
        }
        train.ZeroGrad();
        const float loss = train.Loss(target);
        CHECK(Near(loss, want_loss), "dim %zu, %zu depths, lookback %zu: loss on %zu vertices",
              sh.dim, sh.z_max, sh.span, sh.width);

        train.Backward();
        CHECK(AllNear(train.Grad(), ReferenceGradient(*core, s, want, target)),
              "dim %zu, %zu depths, lookback %zu: gradient", sh.dim, sh.z_max, sh.span);
    }
}

// ---- Loss and the stale-gradient guard ----

void CheckLossAndGuard()
{
    std::printf("loss and the stale-gradient guard\n");
    const auto core = Core::Create(Small());
    Training train(*core, {});
    const std::vector<float> x(16, 0.5f), target(16, 0.f);

    CHECK(Throws([&] { train.Backward(); }), "Backward before any Forward should throw");
    (void)train.Loss(target);
    CHECK(Throws([&] { train.Backward(); }),
          "Loss then Backward before any Forward should throw");
    core->Forward(x);
    CHECK(Throws([&] { train.Backward(); }), "Backward with no Loss should throw");
    (void)train.Loss(target);
    CHECK(!Throws([&] { train.Backward(); }), "Forward, Loss, Backward in order is accepted");
    CHECK(Throws([&] { train.Backward(); }), "a second Backward on one Loss should throw");
    (void)train.Loss(target);
    core->Forward(x);
    CHECK(Throws([&] { train.Backward(); }), "Backward after a newer Forward should throw");

    train.ZeroGrad();
    core->Forward(x);
    (void)train.Loss(target);
    train.Adam();
    CHECK(Throws([&] { train.Backward(); }), "Backward after Adam should throw");

    core->Forward(x);
    (void)train.Loss(target);
    const std::vector<float> copy = core->Weights();
    core->LoadWeights(copy);
    CHECK(Throws([&] { train.Backward(); }), "Backward after LoadWeights should throw");

    core->Forward(x);
    CHECK(train.Loss(std::span<const float>(target).first(4)) >= 0.f,
          "a target of 4 values is a loss on vertices 0 .. 3");
    double want = 0.0;
    for (const float y : core->Output())
        want += 0.5 * static_cast<double>(y) * static_cast<double>(y);
    CHECK(Near(train.Loss(target.data()), want),
          "the loss is half the summed squared error");
    const std::vector<float> longer(17, 0.f);
    CHECK(Throws([&] { (void)train.Loss(longer); }), "a target of N + 1 values should throw");
    CHECK(Throws([&] { (void)train.Loss(std::span<const float>()); }),
          "an empty target should throw");
    CHECK(Throws([&] { (void)train.Loss(static_cast<const float*>(nullptr)); }),
          "a null target should throw");
    CHECK(Throws([&] { (void)train.Loss(target.data(), 0); }), "a target count of 0 should throw");
    CHECK(Throws([&] { (void)train.Loss(target.data(), 17); }),
          "a target count of N + 1 should throw");
}

// ---- Gradient bookkeeping ----

void CheckGradient()
{
    std::printf("gradient\n");
    const auto core = Core::Create(Small());
    Training train(*core, {});
    const std::vector<float> x(16, 1.f), target(16, 0.f);

    CHECK(train.Grad().size() == core->Weights().size(), "one gradient entry per weight");
    train.ZeroGrad();
    core->Forward(x);
    (void)train.Loss(target);
    train.Backward();
    const std::vector<float> once = train.Grad();
    bool any = false;
    for (const float g : once)
        any = any || g != 0.f;
    CHECK(any, "Backward writes a gradient");

    core->Forward(x);
    (void)train.Loss(target);
    train.Backward();
    std::vector<double> twice(once.size());
    for (size_t i = 0; i < once.size(); ++i)
        twice[i] = 2.0 * static_cast<double>(once[i]);
    CHECK(AllNear(train.Grad(), twice), "a second Backward adds to the gradient");

    train.ZeroGrad();
    CHECK(train.Grad() == std::vector<float>(once.size(), 0.f), "ZeroGrad clears it");
    train.AccumulateGrad(once);
    CHECK(train.Grad() == once, "AccumulateGrad adds a gradient in");
    CHECK(Throws([&] {
              train.AccumulateGrad(std::span<const float>(once).first(once.size() - 1));
          }),
          "AccumulateGrad of the wrong length should throw");
}

// ---- Adam ----

void CheckAdam()
{
    std::printf("Adam\n");
    const auto core = Core::Create(Small());
    Training train(*core, {.lr = 0.01f});
    const std::vector<float> before = core->Weights();
    const std::vector<float> x(16, 1.f), target(16, 0.f);

    train.ZeroGrad();
    core->Forward(x);
    (void)train.Loss(target);
    train.Backward();
    train.Adam();
    CHECK(core->Weights() != before, "an Adam step changes the weights");
    CHECK(AllFinite(core->Weights()), "the stepped weights are finite");
    // The first step moves a weight by at most the learning rate.
    bool bounded = true;
    for (size_t i = 0; i < before.size(); ++i)
        bounded = bounded && std::fabs(core->Weights()[i] - before[i]) <= 0.0101f;
    CHECK(bounded, "the first step moves no weight further than lr");

    // A gradient this small squares to a number too small to be a normal
    // float. The step must leave every weight finite, and it is far too
    // small to move one. The main thread and a worker thread can differ
    // here: a toolchain's fast-math start-up code may set the processor
    // to treat such numbers as zero on the main thread only.
    const std::vector<float> tiny(before.size(), 1e-20f);
    const auto unmoved = [](const std::vector<float>& now, const std::vector<float>& then) {
        if (!AllFinite(now))
            return false;
        for (size_t i = 0; i < now.size(); ++i)
            if (std::fabs(now[i] - then[i]) > 1e-6f)
                return false;
        return true;
    };

    const auto main_core = Core::Create(Small());
    Training main_train(*main_core, {});
    main_train.ZeroGrad();
    main_train.AccumulateGrad(tiny);
    main_train.Adam();
    CHECK(unmoved(main_core->Weights(), before), "a tiny gradient on the main thread");

    const auto worker_core = Core::Create(Small());
    Training worker_train(*worker_core, {});
    const std::span<const float> grads[] = {tiny};
    worker_train.BeginStep();
    std::thread([&] { worker_train.StepPart(grads, 0, 1); }).join();
    CHECK(unmoved(worker_core->Weights(), before), "a tiny gradient on a worker thread");
}

// ---- Borrowed weights and a step shared across threads ----

void CheckBorrowingAndParts()
{
    std::printf("borrowed weights and a step in parts\n");
    // 10,752 weights: three of StepPart's blocks, so three parts each
    // have work to do.
    const CoreConfig shape{.dim = 7, .seed = 5, .z_max = 4, .gather_span = 3};
    const TrainingConfig tcfg{.lr = 0.01f};
    const auto owner = Core::Create(shape);
    Training owner_train(*owner, tcfg);
    const size_t n = owner->N();

    const auto borrower = Core::CreateBorrowing(*owner);
    CHECK(borrower->Weights().data() == owner->Weights().data(),
          "a borrowing Core reads the owner's weights");
    CHECK(borrower->N() == n && borrower->ZMax() == 4 && borrower->GatherSpan() == 3,
          "a borrowing Core has the owner's shape");
    const std::vector<float> copy = owner->Weights();
    CHECK(Throws([&] { borrower->LoadWeights(copy); }),
          "LoadWeights on a borrowing Core should throw");
    Training borrower_train(*borrower, tcfg);
    CHECK(Throws([&] { borrower_train.Adam(); }), "Adam on a borrowing Core should throw");
    CHECK(Throws([&] { borrower_train.BeginStep(); }),
          "BeginStep on a borrowing Core should throw");

    std::mt19937_64 rng(7);
    std::vector<std::vector<float>> xs, ts;
    for (int i = 0; i < 4; ++i)
    {
        xs.push_back(Field(rng, n));
        ts.push_back(Field(rng, n));
    }

    // One instance, the four samples in order.
    const auto serial = Core::Create(shape);
    Training serial_train(*serial, tcfg);
    serial_train.ZeroGrad();
    for (int i = 0; i < 4; ++i)
    {
        serial->Forward(xs[i]);
        (void)serial_train.Loss(ts[i]);
        serial_train.Backward();
    }

    // Two workers, each on its own thread with a borrowing Core and its
    // own Training, take every other sample.
    struct Worker
    {
        std::unique_ptr<Core> core;
        std::unique_ptr<Training> train;
    };
    Worker workers[2];
    for (Worker& wk : workers)
    {
        wk.core = Core::CreateBorrowing(*owner);
        wk.train = std::make_unique<Training>(*wk.core, tcfg);
    }
    {
        std::thread threads[2];
        for (int k = 0; k < 2; ++k)
            threads[k] = std::thread([&, k] {
                workers[k].train->ZeroGrad();
                for (int i = k; i < 4; i += 2)
                {
                    workers[k].core->Forward(xs[i]);
                    (void)workers[k].train->Loss(ts[i]);
                    workers[k].train->Backward();
                }
            });
        for (std::thread& t : threads)
            t.join();
    }

    // The merge and the step, first with the plain calls on a twin.
    const auto twin = Core::Create(shape);
    Training twin_train(*twin, tcfg);
    twin_train.ZeroGrad();
    twin_train.AccumulateGrad(workers[0].train->Grad());
    twin_train.AccumulateGrad(workers[1].train->Grad());
    {
        std::vector<double> want(serial_train.Grad().begin(), serial_train.Grad().end());
        CHECK(AllNear(twin_train.Grad(), want),
              "two workers' gradients add up to the serial gradient");
    }
    twin_train.Adam();

    // Then as one step in three parts, each part on its own thread.
    const std::span<const float> grads[] = {workers[0].train->Grad(),
                                            workers[1].train->Grad()};
    owner_train.BeginStep();
    {
        std::thread threads[3];
        for (size_t part = 0; part < 3; ++part)
            threads[part] = std::thread([&, part] { owner_train.StepPart(grads, part, 3); });
        for (std::thread& t : threads)
            t.join();
    }
    CHECK(owner_train.Grad() == twin_train.Grad(),
          "a step in parts leaves the summed gradient in Grad");
    CHECK(owner->Weights() != copy, "a step in parts changes the weights");
    {
        // A tolerance, not equal bits: a compiler may round the square
        // root differently at the start, middle and end of a share.
        std::vector<double> want(twin->Weights().begin(), twin->Weights().end());
        CHECK(AllNear(owner->Weights(), want),
              "a step in three parts on three threads matches the plain Adam step");
    }
    CHECK(borrower->Weights() == owner->Weights(), "the borrowing Core sees the stepped weights");

    borrower->Forward(xs[0]);
    (void)borrower_train.Loss(ts[0]);
    owner_train.BeginStep();
    owner_train.StepPart(grads, 0, 1);
    CHECK(Throws([&] { borrower_train.Backward(); }),
          "Backward on a borrowing Core after the owner's weights changed should throw");

    const auto fresh = Core::Create(shape);
    Training fresh_train(*fresh, tcfg);
    CHECK(Throws([&] { fresh_train.StepPart(grads, 0, 1); }),
          "StepPart before any BeginStep should throw");
    fresh_train.BeginStep();
    CHECK(Throws([&] { fresh_train.StepPart(grads, 1, 1); }),
          "a part that is not below parts should throw");
    const std::span<const float> short_grads[] = {
        std::span<const float>(workers[0].train->Grad()).first(8)};
    CHECK(Throws([&] { fresh_train.StepPart(short_grads, 0, 1); }),
          "a gradient of the wrong length should throw");
    const std::span<const float> own_grads[] = {fresh_train.Grad()};
    CHECK(Throws([&] { fresh_train.StepPart(own_grads, 0, 1); }),
          "StepPart with the Training's own Grad should throw");
}

// ---- A short training run ----

void CheckTraining()
{
    std::printf("a short training run\n");
    // 64 samples on a dim-4 cube. The target at each vertex is half the
    // input of the vertex numbered one below it.
    const auto core = Core::Create(Small());
    Training train(*core, {.lr = 0.01f, .restore_best = true});
    const size_t n = core->N();
    constexpr int kSamples = 64, kBatch = 16, kEpochs = 30;

    std::mt19937_64 rng(0);
    std::vector<std::vector<float>> xs, ts;
    for (int i = 0; i < kSamples; ++i)
    {
        xs.push_back(Field(rng, n));
        std::vector<float> t(n);
        for (size_t v = 0; v < n; ++v)
            t[v] = 0.5f * xs.back()[(v + n - 1) % n];
        ts.push_back(t);
    }
    const auto total_loss = [&] {
        double sum = 0.0;
        for (int i = 0; i < kSamples; ++i)
        {
            core->Forward(xs[i]);
            sum += train.Loss(ts[i]);
        }
        return sum;
    };

    const double first = total_loss();
    double first_epoch = 0.0;
    for (int epoch = 0; epoch < kEpochs; ++epoch)
    {
        train.SetEpoch(epoch, kEpochs);
        double epoch_loss = 0.0;
        for (int start = 0; start < kSamples; start += kBatch)
        {
            train.ZeroGrad();
            for (int i = start; i < start + kBatch; ++i)
            {
                core->Forward(xs[i]);
                epoch_loss += train.Loss(ts[i]);
                train.Backward();
            }
            train.Adam();
        }
        if (epoch == 0)
            first_epoch = epoch_loss;
        train.Observe(static_cast<float>(epoch_loss), epoch);
    }
    const double last = total_loss();

    CHECK(AllFinite(core->Weights()), "the trained weights are finite");
    CHECK(last < 0.5 * first, "30 epochs more than halve the loss (%.3f to %.3f)", first, last);
    CHECK(train.HasBest(), "Observe recorded a best epoch");
    CHECK(train.BestEpoch() >= 0 && train.BestEpoch() < kEpochs,
          "the best epoch is one of the epochs run (%d)", train.BestEpoch());
    CHECK(IsFinite(train.BestMetric())
              && static_cast<double>(train.BestMetric()) <= first_epoch,
          "the best score is finite and no worse than the first epoch's");
}

// ---- The best-weights snapshot ----

void CheckBest()
{
    std::printf("the best-weights snapshot\n");
    const auto core = Core::Create(Small());
    Training train(*core, {.restore_best = true});
    const std::vector<float> start = core->Weights();

    CHECK(!train.HasBest() && train.BestEpoch() == -1 && SameBits(train.BestMetric(), kInf),
          "no best before any Observe: epoch -1, score +infinity");
    bool ignored = true;
    for (const float bad : {kNaN, kInf, kNegInf})
    {
        train.Observe(bad, 0);
        ignored = ignored && !train.HasBest();
    }
    CHECK(ignored, "a non-finite score is not recorded");

    train.Observe(1.f, 3);
    CHECK(train.HasBest() && train.BestEpoch() == 3 && train.BestMetric() == 1.f,
          "a finite score is recorded with its epoch");
    core->LoadWeights(std::vector<float>(start.size(), 0.25f));
    train.Observe(2.f, 4);
    train.Observe(1.f, 5);
    CHECK(train.BestEpoch() == 3, "a worse score or a tie keeps the earlier epoch");
    for (const float bad : {kNaN, kInf, kNegInf})
        train.Observe(bad, 6);
    CHECK(train.BestEpoch() == 3 && train.BestMetric() == 1.f,
          "a non-finite score does not replace the best");
    train.RestoreBest();
    CHECK(core->Weights() == start, "RestoreBest writes the best weights back");

    train.Reset();
    CHECK(!train.HasBest() && train.BestEpoch() == -1 && SameBits(train.BestMetric(), kInf),
          "Reset clears the snapshot");

    Training plain(*core, {});
    plain.Observe(1.f, 0);
    CHECK(!plain.HasBest(), "Observe does nothing when restore_best is off");
}

// ---- The learning-rate schedule ----

void CheckSchedule()
{
    std::printf("the learning-rate schedule\n");
    CHECK(Near(CosineLR(1.f, 0.1f, 0, 10), 1.0), "CosineLR starts at lr_max");
    CHECK(Near(CosineLR(1.f, 0.1f, 9, 10), 0.1), "CosineLR ends at lr_min");
    CHECK(Near(CosineLR(1.f, 0.1f, 5, 11), 0.55), "CosineLR is halfway at the middle epoch");
    CHECK(Near(CosineLR(1.f, 0.1f, -5, 10), 1.0)
              && Near(CosineLR(1.f, 0.1f, 99, 10), 0.1),
          "CosineLR clamps the epoch to the run");
    CHECK(CosineLR(1.f, 0.1f, 0, 1) == 1.f, "CosineLR over one epoch returns lr_max");

    const auto core = Core::Create(Small());
    Training train(*core, {.lr = 0.01f, .lr_min_frac = 0.05f});
    CHECK(train.Lr() == 0.01f, "the rate starts at lr");
    train.SetEpoch(9, 10);
    CHECK(Near(train.Lr(), 0.0005, 1e-4, 0.0), "SetEpoch at the last epoch gives lr * lr_min_frac");
    train.SetEpoch(0, 10);
    CHECK(Near(train.Lr(), 0.01, 1e-4, 0.0), "SetEpoch at epoch 0 gives lr");
    train.SetEpoch(3);
    CHECK(train.Lr() == 0.01f, "SetEpoch with no run length leaves the rate at lr");

    Training decayed(*core, {.lr = 0.01f, .lr_min_frac = 0.05f, .lr_decay_epochs = 5});
    decayed.SetEpoch(7, 10);
    CHECK(Near(decayed.Lr(), 0.0005, 1e-4, 0.0), "past lr_decay_epochs the rate stays at the floor");

    decayed.Reset();
    CHECK(decayed.Lr() == 0.01f, "Reset puts the rate back to lr");
}

// ---- Weights ----

void CheckWeights()
{
    std::printf("weights\n");
    const auto core = Core::Create(Small());
    const size_t count = core->Weights().size();
    CHECK(count == (16 * 4 + 1) * 2 * 4, "dim 4, lookback 2, 4 depths: 520 weights");

    std::vector<float> ramp(count);
    for (size_t i = 0; i < count; ++i)
        ramp[i] = static_cast<float>(i) / static_cast<float>(count);
    core->LoadWeights(ramp);
    CHECK(core->Weights() == ramp, "LoadWeights then Weights returns the same values");

    const auto other = Core::Create(Small());
    other->LoadWeights(core->Weights().data(), count);
    CHECK(other->Weights() == ramp, "the pointer form of LoadWeights loads them too");
    const std::vector<float> x(16, 0.5f);
    core->Forward(x);
    other->Forward(x);
    CHECK(core->Output() == other->Output(), "two Cores with the same weights give the same output");

    CHECK(Throws([&] { core->LoadWeights(std::span<const float>(ramp).first(count - 1)); }),
          "a short blob should throw");
    std::vector<float> longer = ramp;
    longer.push_back(0.f);
    CHECK(Throws([&] { core->LoadWeights(longer); }), "a long blob should throw");
    CHECK(Throws([&] { core->LoadWeights(nullptr, count); }), "a null blob should throw");
    CHECK(Throws([&] { core->LoadWeights(ramp.data(), count - 1); }),
          "a wrong count should throw");
    CHECK(core->Weights() == ramp, "a rejected blob leaves the weights unchanged");
}

} // namespace

int main()
{
    const auto started = std::chrono::steady_clock::now();

    CheckConstruction();
    CheckStartingWeights();
    CheckForward();
    CheckReference();
    CheckLossAndGuard();
    CheckGradient();
    CheckAdam();
    CheckBorrowingAndParts();
    CheckTraining();
    CheckBest();
    CheckSchedule();
    CheckWeights();

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("smoketest: %d checks, %d failed, %.3f s\n", g_checks, g_failed, seconds);
    return g_failed == 0 ? 0 : 1;
}
