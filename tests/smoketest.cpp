// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

// Smoke test of the Core and Training public API: construction and
// argument checks, starting weights that are the same on every platform,
// the forward pass and the gradient against a plain double-precision
// version, batches against single samples, the training step against a
// plain Adam, the same results on any number of threads, a short training
// run that has to learn, the best-weights snapshot, the learning-rate
// schedule, and the Weights / LoadWeights round trip. Every cube is small,
// so the whole run takes about a second. Registered with CTest; exit code
// 0 when every check passes.

#include "Core.h"
#include "Training.h"

#include <algorithm>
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

bool AllFinite(std::span<const float> values)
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

bool AllNear(std::span<const float> got, std::span<const double> want,
             double rtol = 1e-4, double atol = 1e-5)
{
    if (got.size() != want.size())
        return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (!Near(got[i], want[i], rtol, atol))
            return false;
    return true;
}

bool Same(std::span<const float> a, std::span<const float> b)
{
    return std::ranges::equal(a, b, SameBits);
}

std::vector<float> Copy(std::span<const float> values)
{
    return {values.begin(), values.end()};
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
    CHECK(core->Threads() == 1 && core->PinnedThreads() == 0 && back.threads == 1
              && !back.pin_threads,
          "the default is one thread, not pinned");
    CHECK(Core::Create({.dim = 10, .z_max = 2, .threads = 3})->Threads() == 3,
          "a dim-10 cube runs on the 3 threads asked for");
    CHECK(Core::Create({.dim = 10, .z_max = 2, .threads = 64})->Threads() == 8,
          "a dim-10 cube uses at most N / 128 = 8 threads");
    CHECK(Core::Create({.dim = 8, .z_max = 2, .threads = 4})->Threads() == 1,
          "a dim-8 cube uses one thread");
    CHECK(Core::Create({.dim = 9, .z_max = 2, .threads = 0})->Threads() >= 1,
          "threads = 0 picks a number");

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
    for (const float got : core->Weights())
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

    const std::vector<float> longer(17, 0.f);
    CHECK(Throws([&] { a->Forward(longer); }), "an input of N + 1 values should throw");

    std::vector<float> two(32), three(48);
    for (size_t i = 0; i < 32; ++i)
        two[i] = ramp[i % 16] * (i < 16 ? 1.f : -0.5f);
    std::vector<float> both(32);
    const std::vector<float> before = a->Output();
    a->Forward(two, both);
    CHECK(Same(std::span(both).first(16), before) && a->Output() == before,
          "a batch gives a sample's own output, and leaves Output as it was");
    b->Forward(std::span<const float>(two).last(16));
    CHECK(Same(std::span(both).last(16), b->Output()), "so does the batch's second sample");
    CHECK(Throws([&] { a->Forward(two, three); }), "outputs longer than inputs should throw");
    CHECK(Throws([&] { a->Forward(std::span<const float>(two).first(20), std::span(both).first(20)); }),
          "inputs that are not whole fields should throw");
    CHECK(Throws([&] { a->Forward(std::span<const float>(), std::span<float>()); }),
          "a batch of none should throw");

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
    const std::span<const float> w = core.Weights();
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
    const std::span<const float> w = core.Weights();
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
    // dims 4 to 6 are worked through in one chunk, 7 and up in chunks of 128
    const Shape shapes[] = {{4, 3, 2, 16}, {5, 5, 4, 32}, {5, 7, 6, 10}, {4, 2, 2, 1},
                            {6, 4, 3, 64}, {7, 5, 4, 128}, {9, 4, 3, 300}, {10, 3, 2, 1024}};
    // more than the 4 samples that are worked through together
    constexpr size_t kBatch = 6;
    std::mt19937_64 rng(3);
    for (const Shape& sh : shapes)
    {
        const auto core = Core::Create(
            {.dim = sh.dim, .seed = 11, .z_max = sh.z_max, .gather_span = sh.span, .threads = 3});
        Training train(*core, {});
        const size_t n = core->N();
        const std::vector<float> xs = Field(rng, kBatch * n);
        const std::vector<float> ts = Field(rng, kBatch * sh.width);

        std::vector<double> want_out, want_grad(core->Weights().size(), 0.0);
        double want_loss = 0.0;
        for (size_t i = 0; i < kBatch; ++i)
        {
            const std::vector<float> x(&xs[i * n], &xs[i * n] + n);
            const std::vector<float> target(&ts[i * sh.width], &ts[i * sh.width] + sh.width);
            std::vector<double> s;
            const std::vector<double> out = ReferenceForward(*core, x, s);
            want_out.insert(want_out.end(), out.begin(), out.end());
            for (size_t v = 0; v < sh.width; ++v)
            {
                const double d = out[v] - static_cast<double>(target[v]);
                want_loss += 0.5 * d * d;
            }
            const std::vector<double> g = ReferenceGradient(*core, s, out, target);
            for (size_t j = 0; j < g.size(); ++j)
                want_grad[j] += g[j];
        }
        std::vector<float> got(xs.size()), grad(core->Weights().size());
        core->Forward(xs, got);
        CHECK(AllNear(got, want_out), "dim %zu, %zu depths, lookback %zu: output",
              sh.dim, sh.z_max, sh.span);
        const std::vector<float> before = Copy(core->Weights());
        const float loss = train.Gradient(xs, ts, grad);
        CHECK(Near(loss, want_loss), "dim %zu, %zu depths, lookback %zu: loss on %zu vertices",
              sh.dim, sh.z_max, sh.span, sh.width);
        CHECK(AllNear(grad, want_grad), "dim %zu, %zu depths, lookback %zu: gradient",
              sh.dim, sh.z_max, sh.span);
        CHECK(Same(core->Weights(), before), "Gradient changes no weight");
    }
}

// ---- Arguments ----

void CheckArguments()
{
    std::printf("batch arguments\n");
    const auto core = Core::Create(Small());
    Training train(*core, {});
    const std::vector<float> x(32, 0.5f), t(32, 0.f);
    const auto part = [](const std::vector<float>& v, size_t count) {
        return std::span<const float>(v).first(count);
    };
    std::vector<float> grad(core->Weights().size());
    const std::vector<float> before = Copy(core->Weights());
    CHECK(Throws([&] { (void)train.Step(part(x, 0), t); }), "an empty batch should throw");
    CHECK(Throws([&] { (void)train.Step(part(x, 20), t); }),
          "inputs that are not whole fields should throw");
    CHECK(Throws([&] { (void)train.Step(x, part(t, 0)); }), "no targets should throw");
    CHECK(Throws([&] { (void)train.Step(x, part(t, 31)); }),
          "targets that do not divide by the batch size should throw");
    CHECK(Throws([&] { (void)train.Step(part(x, 16), t); }),
          "a target wider than N should throw");
    CHECK(Throws([&] { (void)train.Gradient(x, t, std::span(grad).first(8)); }),
          "a gradient buffer of the wrong length should throw");
    CHECK(Same(core->Weights(), before), "a rejected batch changes no weight");
    std::ranges::fill(grad, 7.f);
    CHECK(Throws([&] { (void)train.Gradient(part(x, 20), t, grad); })
              && Same(grad, std::vector<float>(grad.size(), 7.f)),
          "a rejected batch leaves the gradient buffer as it was");
    CHECK(train.Step(x, part(t, 8)) >= 0.f, "two targets of 4 values are accepted");
}

// ---- The training step ----

void CheckStep()
{
    std::printf("the training step\n");
    // Five steps on batches of changing size, against Adam written the
    // plain way in double, fed with Gradient.
    const TrainingConfig tcfg{.lr = 0.01f, .beta1 = 0.8f, .beta2 = 0.95f, .eps = 1e-6f};
    const CoreConfig shape{.dim = 7, .seed = 5, .z_max = 4, .gather_span = 3};
    const auto core = Core::Create(shape);
    Training train(*core, tcfg);
    const size_t n = core->N(), count = core->Weights().size();
    std::mt19937_64 rng(7);
    std::vector<double> m(count, 0.0), v(count, 0.0);
    std::vector<float> grad(count);
    bool near = true, bounded = true, same_loss = true;
    for (int step = 1; step <= 5; ++step)
    {
        const size_t batch = step % 2 == 0 ? 2 : 5;
        const std::vector<float> xs = Field(rng, batch * n), ts = Field(rng, batch * n);
        const float loss = train.Gradient(xs, ts, grad);
        std::vector<double> want(count);
        for (size_t i = 0; i < count; ++i)
        {
            const double g = grad[i];
            m[i] = 0.8 * m[i] + 0.2 * g;
            v[i] = 0.95 * v[i] + 0.05 * g * g;
            const double mhat = m[i] / (1.0 - std::pow(0.8, step));
            const double vhat = v[i] / (1.0 - std::pow(0.95, step));
            want[i] = core->Weights()[i] - 0.01 * mhat / (std::sqrt(vhat) + 1e-6);
        }
        const std::vector<float> before = Copy(core->Weights());
        same_loss = same_loss && SameBits(train.Step(xs, ts), loss);
        near = near && AllNear(core->Weights(), want);
        // The first step moves a weight by at most the learning rate.
        if (step == 1)
            for (size_t i = 0; i < count; ++i)
                bounded = bounded && std::fabs(core->Weights()[i] - before[i]) <= 0.0101f;
    }
    CHECK(near, "five steps match a plain Adam");
    CHECK(bounded, "the first step moves no weight further than lr");
    CHECK(same_loss, "Step and Gradient return the same loss");

    // Errors this small give gradients whose squares are too small to be
    // normal floats. The step must leave every weight finite, and it is far
    // too small to move one. The main thread and a worker thread can differ
    // here: a toolchain's fast-math start-up code may set the processor to
    // treat such numbers as zero on the main thread only.
    for (const size_t threads : {size_t{1}, size_t{2}})
    {
        const auto tiny = Core::Create({.dim = 9, .z_max = 2, .threads = threads});
        std::vector<float> w = Copy(tiny->Weights());
        for (float& x : w)
            x *= 1e-20f;
        tiny->LoadWeights(w);
        Training tiny_train(*tiny, {});
        const std::vector<float> xs(512, 1.f), ts(512, 0.f);
        (void)tiny_train.Step(xs, ts);
        bool unmoved = AllFinite(tiny->Weights());
        for (size_t i = 0; i < w.size(); ++i)
            unmoved = unmoved && std::fabs(tiny->Weights()[i] - w[i]) <= 1e-6f;
        CHECK(unmoved, "tiny gradients on %zu thread(s)", threads);
    }
}

// ---- Threads ----

void CheckThreads()
{
    std::printf("the same results on any number of threads\n");
    const size_t n = 1024;
    std::mt19937_64 rng(9);
    const std::vector<float> xs = Field(rng, 20 * n), ts = Field(rng, 20 * n);
    std::vector<float> want_w, want_out;
    std::vector<float> want_loss;
    for (const size_t threads : {size_t{1}, size_t{2}, size_t{3}, size_t{8}})
    {
        const auto core = Core::Create({.dim = 10, .seed = 4, .z_max = 5, .gather_span = 4,
                                        .threads = threads});
        Training train(*core, {.lr = 0.01f});
        std::vector<float> loss;
        for (size_t step = 0; step < 6; ++step)
        {
            const size_t batch = 1 + 3 * step; // up to 16
            loss.push_back(train.Step(std::span<const float>(xs).first(batch * n),
                                      std::span<const float>(ts).first(batch * n)));
        }
        std::vector<float> out(xs.size());
        core->Forward(xs, out);
        if (threads == 1)
        {
            want_w = Copy(core->Weights());
            want_out = out;
            want_loss = loss;
            continue;
        }
        CHECK(Same(core->Weights(), want_w), "%zu threads: the same weights, bit for bit", threads);
        CHECK(Same(loss, want_loss), "%zu threads: the same losses", threads);
        CHECK(Same(out, want_out), "%zu threads: the same outputs", threads);
    }
    // Tying the threads to fast cores must not change a result. Whether any
    // are tied depends on the machine.
    const auto pinned = Core::Create({.dim = 10, .seed = 4, .z_max = 5, .gather_span = 4,
                                      .threads = 4, .pin_threads = true});
    Training train(*pinned, {.lr = 0.01f});
    for (size_t step = 0; step < 6; ++step)
    {
        const size_t batch = 1 + 3 * step;
        (void)train.Step(std::span<const float>(xs).first(batch * n),
                         std::span<const float>(ts).first(batch * n));
    }
    std::vector<float> out(xs.size());
    pinned->Forward(xs, out);
    CHECK(pinned->Config().pin_threads && pinned->PinnedThreads() <= pinned->Threads(),
          "pin_threads: %zu of %zu threads tied to a fast core",
          pinned->PinnedThreads(), pinned->Threads());
    CHECK(Same(pinned->Weights(), want_w) && Same(out, want_out),
          "pin_threads: the same weights and outputs");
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
    constexpr size_t kSamples = 64, kBatch = 16;
    constexpr int kEpochs = 30;

    std::mt19937_64 rng(0);
    const std::vector<float> xs = Field(rng, kSamples * n);
    std::vector<float> ts(xs.size());
    for (size_t i = 0; i < kSamples; ++i)
        for (size_t v = 0; v < n; ++v)
            ts[i * n + v] = 0.5f * xs[i * n + (v + n - 1) % n];
    const auto total_loss = [&] {
        std::vector<float> out(xs.size());
        core->Forward(xs, out);
        double sum = 0.0;
        for (size_t i = 0; i < out.size(); ++i)
            sum += 0.5 * (static_cast<double>(out[i]) - ts[i]) * (static_cast<double>(out[i]) - ts[i]);
        return sum;
    };

    const double first = total_loss();
    double first_epoch = 0.0;
    for (int epoch = 0; epoch < kEpochs; ++epoch)
    {
        train.SetEpoch(epoch, kEpochs);
        double epoch_loss = 0.0;
        for (size_t start = 0; start < kSamples; start += kBatch)
            epoch_loss += train.Step(std::span<const float>(xs).subspan(start * n, kBatch * n),
                                     std::span<const float>(ts).subspan(start * n, kBatch * n));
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
    const std::vector<float> start = Copy(core->Weights());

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
    CHECK(Same(core->Weights(), start), "RestoreBest writes the best weights back");

    train.Reset();
    CHECK(!train.HasBest() && train.BestEpoch() == -1 && SameBits(train.BestMetric(), kInf),
          "Reset clears the snapshot");
    {
        // After Reset the next step is a first step again.
        const std::vector<float> x(16, 1.f), t(16, 0.f);
        const auto twin = Core::Create(Small());
        Training twin_train(*twin, {.restore_best = true});
        twin_train.Reset(); // before any step: nothing to clear
        (void)train.Step(x, t);
        core->LoadWeights(start);
        train.Reset();
        (void)train.Step(x, t);
        (void)twin_train.Step(x, t);
        CHECK(Same(core->Weights(), twin->Weights()), "Reset clears Adam's running averages");
    }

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
    CHECK(Same(core->Weights(), ramp), "LoadWeights then Weights returns the same values");

    const auto other = Core::Create(Small());
    other->LoadWeights(core->Weights());
    const std::vector<float> x(16, 0.5f);
    core->Forward(x);
    other->Forward(x);
    CHECK(core->Output() == other->Output(), "two Cores with the same weights give the same output");

    CHECK(Throws([&] { core->LoadWeights(std::span<const float>(ramp).first(count - 1)); }),
          "a short blob should throw");
    std::vector<float> longer = ramp;
    longer.push_back(0.f);
    CHECK(Throws([&] { core->LoadWeights(longer); }), "a long blob should throw");
    CHECK(Same(core->Weights(), ramp), "a rejected blob leaves the weights unchanged");
}

} // namespace

int main()
{
    const auto started = std::chrono::steady_clock::now();

    CheckConstruction();
    CheckStartingWeights();
    CheckForward();
    CheckReference();
    CheckArguments();
    CheckStep();
    CheckThreads();
    CheckTraining();
    CheckBest();
    CheckSchedule();
    CheckWeights();

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("smoketest: %d checks, %d failed, %.3f s\n", g_checks, g_failed, seconds);
    return g_failed == 0 ? 0 : 1;
}
