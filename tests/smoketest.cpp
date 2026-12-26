// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

// Smoke test of the Core and Training public API: construction and
// argument checks, starting weights that are the same on every platform,
// the forward pass and the gradient against a plain double-precision
// version, batches against single samples, the training step against a
// plain version of it, the same results on any number of threads, a short
// training run that has to learn, the best-weights snapshot, the
// learning-rate schedule, and loading weights. All cubes but one are small,
// so the whole run takes a few seconds. Registered with CTest; exit code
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

using lcn::Core;
using lcn::CoreConfig;
using lcn::CosineLR;
using lcn::Training;
using lcn::TrainingConfig;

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

// Every weight as a plain number: the neighbor weights with their scales
// applied, then the self-tap numbers.
std::vector<double> PlainWeights(const Core& core)
{
    const std::span<const int16_t> w = core.Weights();
    const std::span<const float> s = core.Shared();
    const size_t n = core.N();
    std::vector<double> out(w.size());
    for (size_t i = 0; i < w.size(); ++i)
        out[i] = static_cast<double>(s[i / n]) * w[i] / 32768.0;
    out.insert(out.end(), s.begin() + static_cast<std::ptrdiff_t>(w.size() / n), s.end());
    return out;
}

// A network's weights, to compare with later.
struct Snapshot
{
    std::vector<int16_t> weights;
    std::vector<float> shared;
};

Snapshot Copy(const Core& core)
{
    const auto w = core.Weights();
    const auto s = core.Shared();
    return {{w.begin(), w.end()}, {s.begin(), s.end()}};
}

bool Same(const Core& core, const Snapshot& want)
{
    return std::ranges::equal(core.Weights(), want.weights)
        && Same(core.Shared(), want.shared);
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

// The smallest network the tests use: dim 7, lookback 2, 4 depths.
constexpr size_t kSmallN = 128;
CoreConfig Small(uint64_t seed = 934791766227647176)
{
    return {.dim = 7, .seed = seed, .z_max = 4, .gather_span = 2};
}

// ---- Construction ----

void CheckConstruction()
{
    std::printf("construction\n");
    const auto core = Core::Create({.dim = 7, .seed = 99, .z_max = 3, .gather_span = 2});
    CHECK(core->Dim() == 7 && core->N() == 128 && core->ZMax() == 3
              && core->GatherSpan() == 2 && core->Seed() == 99,
          "a dim-7 cube reports its sizes and seed");
    CHECK(core->Weights().size() == 128 * 7 * 2 * 3,
          "the neighbor weights are N * dim * gather_span * z_max");
    CHECK(core->Shared().size() == (7 + 1) * 2 * 3,
          "the shared numbers are (dim + 1) * gather_span * z_max");
    CHECK(core->Output() == std::vector<float>(128, 0.f),
          "the output is zeros before the first Forward");
    const CoreConfig back = core->Config();
    CHECK(back.dim == 7 && back.seed == 99 && back.z_max == 3 && back.gather_span == 2,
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

    const auto defaults = Core::Create({.dim = 7});
    CHECK(defaults->ZMax() == 7, "z_max = 0 resolves to dim");
    CHECK(defaults->GatherSpan() == 3, "the default gather_span is 3");
    CHECK(defaults->Config().z_max == 7, "Config returns the resolved z_max");

    CHECK(Throws([] { (void)Core::Create({.dim = 6}); }), "dim 6 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 25}); }), "dim 25 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 7, .gather_span = 1}); }),
          "gather_span 1 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 7, .gather_span = 7}); }),
          "gather_span 7 should throw");
    CHECK(Throws([] { (void)Core::Create({.dim = 7, .z_max = 1}); }),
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
// of six engine outputs summed and centered in integers. For a neighbor
// weight that is taken times 512 and rounded to the nearest whole number,
// here in integers too; for a self-tap it is multiplied once, by a standard
// deviation built from integer steps, and narrowed to float.
bool StartingWeightsMatch(size_t dim, size_t span, uint64_t seed)
{
    const auto core = Core::Create({.dim = dim, .seed = seed, .gather_span = span});
    std::mt19937_64 rng(seed);
    const double sd =
        static_cast<double>(WholeRoot((uint64_t{1} << 62) / (dim * span))) * 0x1p-31;
    const auto draw_one = [&] {
        uint64_t sum = 0;
        for (int draw = 0; draw < 6; ++draw)
        {
            const uint64_t r = rng();
            sum += (r >> 32) + (r & 0xFFFFFFFFu);
        }
        return static_cast<int64_t>(sum) - 6 * int64_t{0xFFFFFFFF};
    };
    for (const int16_t got : core->Weights())
        if (got != (draw_one() + (int64_t{1} << 22)) >> 23)
            return false;
    const size_t taps = dim * span * core->ZMax();
    for (size_t j = 0; j < core->Shared().size(); ++j)
    {
        const float want = static_cast<float>(
            j < taps ? sd * 64.0 : static_cast<double>(draw_one()) * 0x1p-32 * sd);
        if (!SameBits(core->Shared()[j], want))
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
    CHECK(StartingWeightsMatch(7, 2, 7), "dim 7, lookback 2: every weight, bit for bit");
    CHECK(StartingWeightsMatch(8, 3, 934791766227647176),
          "dim 8, lookback 3: every weight, bit for bit");
    CHECK(StartingWeightsMatch(9, 6, ~uint64_t{0}),
          "dim 9, lookback 6: every weight, bit for bit");
}

// ---- Forward ----

void CheckForward()
{
    std::printf("forward\n");
    constexpr size_t n = kSmallN;
    std::vector<float> ramp(n);
    for (size_t i = 0; i < n; ++i)
        ramp[i] = -1.f + 2.f * static_cast<float>(i) / static_cast<float>(n - 1);

    const auto a = Core::Create(Small(7));
    const auto b = Core::Create(Small(7));
    a->Forward(ramp);
    b->Forward(ramp);
    CHECK(a->Output().size() == n, "the output has N entries");
    CHECK(a->Output() == b->Output(), "the same seed and input give the same output");
    CHECK(AllFinite(a->Output()), "the output is finite");

    const auto c = Core::Create(Small(8));
    c->Forward(ramp);
    CHECK(a->Output() != c->Output(), "another seed gives another output");

    const std::vector<float> longer(n + 1, 0.f);
    CHECK(Throws([&] { a->Forward(longer); }), "an input of N + 1 values should throw");

    std::vector<float> two(2 * n), three(3 * n);
    for (size_t i = 0; i < 2 * n; ++i)
        two[i] = ramp[i % n] * (i < n ? 1.f : -0.5f);
    std::vector<float> both(2 * n);
    const std::vector<float> before = a->Output();
    a->Forward(two, both);
    CHECK(Same(std::span(both).first(n), before) && a->Output() == before,
          "a batch gives a sample's own output, and leaves Output as it was");
    b->Forward(std::span<const float>(two).last(n));
    CHECK(Same(std::span(both).last(n), b->Output()), "so does the batch's second sample");
    CHECK(Throws([&] { a->Forward(two, three); }), "outputs longer than inputs should throw");
    CHECK(Throws([&] { a->Forward(std::span<const float>(two).first(n + 4), std::span(both).first(n + 4)); }),
          "inputs that are not whole fields should throw");
    CHECK(Throws([&] { a->Forward(std::span<const float>(), std::span<float>()); }),
          "a batch of none should throw");

    // No tanh confines the output. With every weight 1 and a saturating
    // input, each depth before the last writes tanh(large) = 1, so the
    // last depth sums (dim + 1) * gather_span ones, self-tap included.
    Snapshot ones = Copy(*a);
    std::ranges::fill(ones.weights, int16_t{16384}); // half of the scale
    std::fill_n(ones.shared.begin(), ones.weights.size() / n, 2.f);
    std::fill(ones.shared.begin() + static_cast<std::ptrdiff_t>(ones.weights.size() / n),
              ones.shared.end(), 1.f);
    a->LoadWeights(ones.weights, ones.shared);
    a->Forward(std::vector<float>(n, 100.f));
    bool unbounded = true;
    for (const float y : a->Output())
        unbounded = unbounded && Near(y, 16.0);
    CHECK(unbounded, "the last depth writes its raw sum: 16 at every vertex");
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
    const std::vector<double> w = PlainWeights(core);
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
                    sum += w[((z * dim + axis) * span + k) * n + v]
                        * s[(z + k) * n + (v ^ (size_t{1} << axis))];
            for (size_t k = 0; k < span; ++k)
                sum += w[z_max * dim * span * n + z * span + k]
                    * s[(z + k) * n + v];
            s[(z + span) * n + v] = (z + 1 < z_max) ? std::tanh(sum) : sum;
        }
    }
    const auto last = s.begin() + static_cast<std::ptrdiff_t>((z_max + span - 1) * n);
    return std::vector<double>(last, s.end());
}

// The gradient of half the summed squared error, the plain way in double,
// laid out as Training::Gradient's. A short target covers vertices
// 0 .. target.size() - 1.
std::vector<double> ReferenceGradient(const Core& core, const std::vector<double>& s,
                                      const std::vector<double>& out,
                                      const std::vector<float>& target)
{
    const size_t n = core.N(), dim = core.Dim(), span = core.GatherSpan();
    const size_t z_max = core.ZMax();
    const std::vector<double> w = PlainWeights(core);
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
                    ds[(z + k) * n + u] += inc[v] * w[off + v];
                }
            }
        }
        for (size_t k = 0; k < span; ++k)
        {
            const size_t off = z_max * dim * span * n + z * span + k;
            for (size_t v = 0; v < n; ++v)
            {
                dw[off] += inc[v] * s[(z + k) * n + v];
                ds[(z + k) * n + v] += inc[v] * w[off];
            }
        }
    }
    // The scales' gradients go in between: the sum, over the vertices, of
    // the weight's gradient times what the weight would be at scale 1.
    const size_t taps = z_max * dim * span;
    std::vector<double> scales(taps, 0.0);
    for (size_t i = 0; i < taps * n; ++i)
        scales[i / n] += dw[i] * core.Weights()[i] / 32768.0;
    dw.insert(dw.begin() + static_cast<std::ptrdiff_t>(taps * n), scales.begin(), scales.end());
    return dw;
}

void CheckReference()
{
    std::printf("forward and backward against a plain double version\n");
    struct Shape
    {
        size_t dim, z_max, span, width;
    };
    // width below N is a loss on vertices 0 .. width - 1 only. From dim 16
    // on, a group of vertices (lcn::Shape::Groups) is more than one chunk.
    const Shape shapes[] = {{7, 3, 2, 128}, {7, 7, 6, 10}, {7, 2, 2, 1}, {8, 5, 4, 256},
                            {9, 4, 3, 300}, {10, 3, 2, 1024}, {16, 2, 2, 40000}};
    // more than the 4 samples that are worked through together
    constexpr size_t kBatch = 6;
    std::mt19937_64 rng(3);
    for (const Shape& sh : shapes)
    {
        const auto core = Core::Create(
            {.dim = sh.dim, .seed = 11, .z_max = sh.z_max, .gather_span = sh.span, .threads = 3});
        // a few steps first, so that the scales differ, and one below zero
        Training train(*core, {.lr = 0.05f});
        const size_t n = core->N();
        for (int step = 0; step < 3; ++step)
            (void)train.Step(Field(rng, n), Field(rng, sh.width));
        Snapshot changed = Copy(*core);
        changed.shared[1] *= -1.f;
        core->LoadWeights(changed.weights, changed.shared);
        const size_t count = core->Weights().size() + core->Shared().size();
        const std::vector<float> xs = Field(rng, kBatch * n);
        const std::vector<float> ts = Field(rng, kBatch * sh.width);

        std::vector<double> want_out, want_grad(count, 0.0);
        std::vector<double> last_grad; // the last sample's own
        double want_loss = 0.0, last_loss = 0.0;
        for (size_t i = 0; i < kBatch; ++i)
        {
            const std::vector<float> x(&xs[i * n], &xs[i * n] + n);
            const std::vector<float> target(&ts[i * sh.width], &ts[i * sh.width] + sh.width);
            std::vector<double> s;
            const std::vector<double> out = ReferenceForward(*core, x, s);
            want_out.insert(want_out.end(), out.begin(), out.end());
            last_loss = 0.0;
            for (size_t v = 0; v < sh.width; ++v)
            {
                const double d = out[v] - static_cast<double>(target[v]);
                last_loss += 0.5 * d * d;
            }
            want_loss += last_loss;
            last_grad = ReferenceGradient(*core, s, out, target);
            for (size_t j = 0; j < last_grad.size(); ++j)
                want_grad[j] += last_grad[j];
        }
        std::vector<float> got(xs.size()), grad(count);
        core->Forward(xs, got);
        CHECK(AllNear(got, want_out), "dim %zu, %zu depths, lookback %zu: output",
              sh.dim, sh.z_max, sh.span);
        const Snapshot before = Copy(*core);
        const float loss = train.Gradient(xs, ts, grad);
        CHECK(Near(loss, want_loss), "dim %zu, %zu depths, lookback %zu: loss on %zu vertices",
              sh.dim, sh.z_max, sh.span, sh.width);
        // rounding errors grow with the terms that are added up, also where
        // these cancel to almost nothing
        const auto near_gradient = [&](const std::vector<double>& want) {
            double largest = 0.0;
            for (const double g : want)
                largest = std::max(largest, std::fabs(g));
            return AllNear(grad, want, 1e-4, 1e-5 + 1e-6 * largest);
        };
        CHECK(near_gradient(want_grad), "dim %zu, %zu depths, lookback %zu: gradient",
              sh.dim, sh.z_max, sh.span);
        // now with memory laid out for more samples than the batch has
        const float one = train.Gradient(std::span<const float>(xs).last(n),
                                         std::span<const float>(ts).last(sh.width), grad);
        CHECK(Near(one, last_loss) && near_gradient(last_grad),
              "dim %zu, %zu depths, lookback %zu: one sample after a batch of %zu",
              sh.dim, sh.z_max, sh.span, kBatch);
        CHECK(Same(*core, before), "Gradient changes no weight");
    }
}

// ---- Arguments ----

void CheckArguments()
{
    std::printf("batch arguments\n");
    const auto core = Core::Create(Small());
    Training train(*core, {});
    constexpr size_t n = kSmallN;
    const std::vector<float> x(2 * n, 0.5f), t(2 * n, 0.f);
    const auto part = [](const std::vector<float>& v, size_t count) {
        return std::span<const float>(v).first(count);
    };
    std::vector<float> grad(core->Weights().size() + core->Shared().size());
    const Snapshot before = Copy(*core);
    CHECK(Throws([&] { (void)train.Step(part(x, 0), t); }), "an empty batch should throw");
    CHECK(Throws([&] { (void)train.Step(part(x, n + 4), t); }),
          "inputs that are not whole fields should throw");
    CHECK(Throws([&] { (void)train.Step(x, part(t, 0)); }), "no targets should throw");
    CHECK(Throws([&] { (void)train.Step(x, part(t, 2 * n - 1)); }),
          "targets that do not divide by the batch size should throw");
    CHECK(Throws([&] { (void)train.Step(part(x, n), t); }),
          "a target wider than N should throw");
    CHECK(Throws([&] { (void)train.Gradient(x, t, std::span(grad).first(8)); }),
          "a gradient buffer of the wrong length should throw");
    CHECK(Same(*core, before), "a rejected batch changes no weight");
    std::ranges::fill(grad, 7.f);
    CHECK(Throws([&] { (void)train.Gradient(part(x, n + 4), t, grad); })
              && Same(grad, std::vector<float>(grad.size(), 7.f)),
          "a rejected batch leaves the gradient buffer as it was");
    CHECK(train.Step(x, part(t, 8)) >= 0.f, "two targets of 4 values are accepted");
}

// ---- The training step ----

// What three steps should do to each stored weight on average, written the
// plain way in double: two on the batch xs, ts, with gradient grad, and one
// on another batch, with gradient grad3. The learning rate is so small that
// the weights, and so the gradients, hardly change meanwhile. The first step
// only measures; the other two move the weights. The result comes in two
// parts, to be added up: what is due to the first batch, and to the other.
struct Change
{
    std::vector<double> first, other;
};

Change ReferenceChange(const Core& core, const std::vector<float>& xs,
                                    const std::vector<float>& ts,
                                    const std::vector<float>& grad,
                                    const std::vector<float>& grad3, double lr)
{
    const size_t n = core.N(), dim = core.Dim(), span = core.GatherSpan();
    const size_t z_max = core.ZMax(), batch = xs.size() / n;
    // the mean square, over the batch, of every vertex's value in the
    // fields the depths read, and of its error at the depths' outputs
    std::vector<double> value(z_max * n, 0.0), error(z_max * n, 0.0);
    for (size_t i = 0; i < batch; ++i)
    {
        std::vector<double> s;
        const std::vector<float> x(&xs[i * n], &xs[i * n] + n);
        const std::vector<double> out = ReferenceForward(core, x, s);
        for (size_t j = 0; j < z_max * n; ++j)
            value[j] += s[(span - 1) * n + j] * s[(span - 1) * n + j] / static_cast<double>(batch);
        // the error at vertex v of depth z is the gradient of a self-tap
        // that only v has, over what that self-tap reads; read it off the
        // way back instead
        std::vector<double> ds(s.size(), 0.0);
        const std::vector<double> w = PlainWeights(core);
        for (size_t v = 0; v < n; ++v)
            ds[(z_max + span - 1) * n + v] = out[v] - static_cast<double>(ts[i * n + v]);
        for (size_t z = z_max; z-- > 0;)
            for (size_t v = 0; v < n; ++v)
            {
                const double y = s[(z + span) * n + v];
                const double inc = ds[(z + span) * n + v] * (z + 1 < z_max ? 1.0 - y * y : 1.0);
                error[z * n + v] += inc * inc / static_cast<double>(batch);
                for (size_t k = 0; k < span; ++k)
                {
                    ds[(z + k) * n + v] += inc * w[z_max * dim * span * n + z * span + k];
                    for (size_t axis = 0; axis < dim; ++axis)
                        ds[(z + k) * n + (v ^ (size_t{1} << axis))] +=
                            inc * w[((z * dim + axis) * span + k) * n + v];
                }
            }
    }
    const auto even = [n](std::vector<double>& squares) {
        for (size_t at = 0; at < squares.size(); at += n)
        {
            double mean = 0.0;
            for (size_t v = 0; v < n; ++v)
                mean += squares[at + v] / static_cast<double>(n);
            for (size_t v = 0; v < n; ++v)
                squares[at + v] = std::sqrt(mean / (squares[at + v] + 0.02 * mean));
        }
    };
    even(value);
    even(error);

    const double sd = 1.0 / std::sqrt(static_cast<double>(dim * span));
    Change change{std::vector<double>(core.Weights().size(), 0.0),
                  std::vector<double>(core.Weights().size(), 0.0)};
    for (size_t z = 0; z < z_max; ++z)
        for (size_t axis = 0; axis < dim; ++axis)
            for (size_t k = 0; k < span; ++k)
            {
                if (z + k + 1 < span)
                    continue; // always reads zeros
                const size_t off = ((z * dim + axis) * span + k) * n;
                double plain = 0.0, evened = 0.0;
                std::vector<double> g(n), g3(n);
                for (size_t v = 0; v < n; ++v)
                {
                    const size_t u = v ^ (size_t{1} << axis);
                    const double both = error[z * n + v] * value[(z + k + 1 - span) * n + u];
                    g[v] = grad[off + v] * both;
                    g3[v] = grad3[off + v] * both;
                    plain += static_cast<double>(grad[off + v]) * grad[off + v] / static_cast<double>(n);
                    evened += g[v] * g[v] / static_cast<double>(n);
                }
                // usual size at step 2: step 1's, before anything was evened
                // out; at step 3: both, the later one counting more
                const double size2 = std::sqrt(plain);
                const double size3 = std::sqrt((0.99 * plain + evened) / 1.99);
                const double steps = lr * 512.0 / sd;
                const double sign = core.Shared()[off / n] < 0.f ? -1.0 : 1.0;
                for (size_t v = 0; v < n; ++v)
                {
                    // no gradient counts as more than 4 times the usual size
                    const double m2 = 0.1 * std::clamp(g[v] / size2, -4.0, 4.0);
                    const double now3 = std::clamp(g3[v] / size3, -4.0, 4.0);
                    // the average after step 3 is 0.9 * m2 + 0.1 * now3;
                    // it started from 0, so the steps are m2 / (1 - 0.9) and
                    // that / (1 - 0.9^2)
                    change.first[off + v] = -sign * steps * (m2 / 0.1 + 0.9 * m2 / 0.19);
                    change.other[off + v] = -sign * steps * 0.1 * now3 / 0.19;
                }
            }
    return change;
}

void CheckStep()
{
    std::printf("the training step\n");
    // dim 8 has edges that lead to another chunk of 128 vertices
    for (const size_t dim : {size_t{7}, size_t{8}})
    {
        // The change of a weight is rounded at random, by numbers that
        // follow from the Core's seed. So take the same three steps with
        // many seeds and average.
        constexpr float kLr = 1e-4f;
        const int kSeeds = dim == 7 ? 3000 : 1500;
        const CoreConfig shape{.dim = dim, .seed = 5, .z_max = 3, .gather_span = 2};
        const auto start = Core::Create(shape);
        Snapshot from = Copy(*start);
        from.shared[2 * dim - 1] *= -1.f; // depth 0, last axis, the tap that reads the input
        start->LoadWeights(from.weights, from.shared);
        const size_t n = start->N(), count = from.weights.size();
        std::mt19937_64 rng(7);
        const std::vector<float> xs = Field(rng, 5 * n), ts = Field(rng, 5 * n);
        const std::vector<float> xs3 = Field(rng, 5 * n), ts3 = Field(rng, 5 * n);
        std::vector<float> grad(count + from.shared.size()), grad3(grad.size());
        Training probe(*start, {});
        const float want_loss = probe.Gradient(xs, ts, grad);
        (void)probe.Gradient(xs3, ts3, grad3);
        const Change want = ReferenceChange(*start, xs, ts, grad, grad3, kLr);

        std::vector<double> sum(count, 0.0);
        bool same_loss = true, still = true, shared_near = true;
        for (int i = 0; i < kSeeds; ++i)
        {
            CoreConfig cfg = shape;
            cfg.seed = 1000 + static_cast<uint64_t>(i);
            const auto core = Core::Create(cfg);
            core->LoadWeights(from.weights, from.shared);
            Training train(*core, {.lr = kLr});
            same_loss = same_loss && SameBits(train.Step(xs, ts), want_loss);
            still = still && std::ranges::equal(core->Weights(), from.weights);
            // Adam's first step is lr, against the gradient's sign
            for (size_t j = 0; i == 0 && j < from.shared.size(); ++j)
            {
                const float g = grad[count + j];
                const double step = g == 0.f ? 0.0 : g > 0.f ? -1e-4 : 1e-4;
                shared_near = shared_near
                    && Near(core->Shared()[j], static_cast<double>(from.shared[j]) + step, 0.0, 3e-6);
            }
            (void)train.Step(xs, ts);
            (void)train.Step(xs3, ts3);
            for (size_t j = 0; j < count; ++j)
                sum[j] += core->Weights()[j] - from.weights[j];
        }
        CHECK(same_loss, "Step and Gradient return the same loss");
        CHECK(still, "the first step moves no neighbor weight");
        CHECK(shared_near, "the first step moves each shared number by lr");
        // The average is off by chance too, by about sqrt(1/2 / seeds); six
        // times that is never seen in this many weights.
        double worst = 0.0, largest = 0.0;
        double aa = 0.0, ab = 0.0, bb = 0.0, ga = 0.0, gb = 0.0;
        for (size_t j = 0; j < count; ++j)
        {
            const double got = sum[j] / kSeeds, a = want.first[j], b = want.other[j];
            worst = std::max(worst, std::fabs(got - (a + b)));
            largest = std::max(largest, std::fabs(a + b));
            aa += a * a;
            ab += a * b;
            bb += b * b;
            ga += got * a;
            gb += got * b;
        }
        CHECK(worst < 6.0 * std::sqrt(0.5 / kSeeds) + 0.02 * largest,
              "dim %zu: three steps match a plain version on average: off by at most %.3f, largest change %.3f",
              dim, worst, largest);
        // Over all weights together chance hardly matters: how much of each
        // part the change contains, by least squares.
        const double det = aa * bb - ab * ab;
        const double share_a = (ga * bb - gb * ab) / det, share_b = (gb * aa - ga * ab) / det;
        CHECK(std::fabs(share_a - 1.0) < 0.01 && std::fabs(share_b - 1.0) < 0.01,
              "and each batch counts as it should: %.4f and %.4f of the plain version's",
              share_a, share_b);
    }

    // Weights at the end of their range stay in it.
    {
        const auto core = Core::Create(Small());
        Snapshot edge = Copy(*core);
        for (size_t i = 0; i < edge.weights.size(); ++i)
            edge.weights[i] = i % 2 == 0 ? 32767 : -32767;
        for (float& x : edge.shared)
            x *= 0.01f;
        core->LoadWeights(edge.weights, edge.shared);
        Training train(*core, {.lr = 10.f});
        std::mt19937_64 rng(1);
        for (int step = 0; step < 5; ++step)
            (void)train.Step(Field(rng, kSmallN), Field(rng, kSmallN));
        bool inside = true, moved = false;
        for (const int16_t w : core->Weights())
        {
            inside = inside && w >= -32767;
            moved = moved || std::abs(w) != 32767;
        }
        CHECK(inside && moved, "huge steps keep every weight within its range");
    }

    // One batch with errors far larger than usual moves no weight by more
    // than 4 usual steps.
    {
        const auto core = Core::Create({.dim = 7, .seed = 6, .z_max = 3, .gather_span = 2});
        Training train(*core, {.lr = 0.01f});
        std::mt19937_64 rng(2);
        for (int step = 0; step < 3; ++step)
            (void)train.Step(Field(rng, 8 * 128), Field(rng, 8 * 128));
        const Snapshot before = Copy(*core);
        std::vector<float> wild = Field(rng, 8 * 128);
        for (float& x : wild)
            x *= 1000.f;
        (void)train.Step(Field(rng, 8 * 128), wild);
        int most = 0;
        for (size_t i = 0; i < before.weights.size(); ++i)
            most = std::max(most, std::abs(core->Weights()[i] - before.weights[i]));
        // a usual step in stored numbers; the average is over 3 steps so far
        const double usual = 0.01 * 512.0 * std::sqrt(7.0 * 2.0) / (1.0 - 0.9 * 0.9 * 0.9);
        CHECK(most > usual && most <= 4.0 * usual + 1.0,
              "a wild batch moves a weight by at most %d, limit %.0f", most, 4.0 * usual + 1.0);
    }

    // Errors this small give gradients whose squares are too small to be
    // normal floats. The step must leave every weight finite, and it is far
    // too small to learn from: no neighbor weight moves. The main thread and
    // a worker thread can differ here: a toolchain's fast-math start-up code
    // may set the processor to treat such numbers as zero on the main thread
    // only.
    for (const size_t threads : {size_t{1}, size_t{2}})
    {
        const auto tiny = Core::Create({.dim = 9, .z_max = 2, .threads = threads});
        Snapshot small = Copy(*tiny);
        for (float& x : small.shared)
            x *= 1e-20f;
        tiny->LoadWeights(small.weights, small.shared);
        Training tiny_train(*tiny, {});
        const std::vector<float> xs(512, 1.f), ts(512, 0.f);
        // one step only: it moves the shared numbers to a normal size
        (void)tiny_train.Step(xs, ts);
        CHECK(AllFinite(tiny->Shared()) && std::ranges::equal(tiny->Weights(), small.weights),
              "tiny gradients on %zu thread(s)", threads);
    }
}

// ---- Threads ----

void CheckThreads()
{
    std::printf("the same results on any number of threads\n");
    const size_t n = 1024;
    std::mt19937_64 rng(9);
    const std::vector<float> xs = Field(rng, 20 * n), ts = Field(rng, 20 * n);
    Snapshot want_w;
    std::vector<float> want_out;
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
            want_w = Copy(*core);
            want_out = out;
            want_loss = loss;
            continue;
        }
        CHECK(Same(*core, want_w), "%zu threads: the same weights, bit for bit", threads);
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
    CHECK(Same(*pinned, want_w) && Same(out, want_out),
          "pin_threads: the same weights and outputs");
}

// ---- A short training run ----

void CheckTraining()
{
    std::printf("a short training run\n");
    // 256 samples on a dim-7 cube. The target at each vertex is half the
    // input of the vertex across axis 0.
    const auto core = Core::Create(Small());
    Training train(*core, {.lr = 0.01f, .restore_best = true});
    const size_t n = core->N();
    constexpr size_t kSamples = 256, kBatch = 16;
    constexpr int kEpochs = 30;

    std::mt19937_64 rng(0);
    const std::vector<float> xs = Field(rng, kSamples * n);
    std::vector<float> ts(xs.size());
    for (size_t i = 0; i < kSamples; ++i)
        for (size_t v = 0; v < n; ++v)
            ts[i * n + v] = 0.5f * xs[i * n + (v ^ 1)];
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

    CHECK(AllFinite(core->Shared()), "the shared numbers are finite");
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
    const Snapshot start = Copy(*core);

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
    core->LoadWeights(std::vector<int16_t>(start.weights.size(), 100), start.shared);
    train.Observe(2.f, 4);
    train.Observe(1.f, 5);
    CHECK(train.BestEpoch() == 3, "a worse score or a tie keeps the earlier epoch");
    for (const float bad : {kNaN, kInf, kNegInf})
        train.Observe(bad, 6);
    CHECK(train.BestEpoch() == 3 && train.BestMetric() == 1.f,
          "a non-finite score does not replace the best");
    train.RestoreBest();
    CHECK(Same(*core, start), "RestoreBest writes the best weights back");

    train.Reset();
    CHECK(!train.HasBest() && train.BestEpoch() == -1 && SameBits(train.BestMetric(), kInf),
          "Reset clears the snapshot");
    {
        // After Reset the next step is a first step again.
        const std::vector<float> x(kSmallN, 1.f), t(kSmallN, 0.f);
        const auto twin = Core::Create(Small());
        Training twin_train(*twin, {.restore_best = true});
        twin_train.Reset(); // before any step: nothing to clear
        const auto steps = [&](Training& tr) {
            for (int step = 0; step < 3; ++step)
                (void)tr.Step(x, t);
        };
        steps(train);
        core->LoadWeights(start.weights, start.shared);
        train.Reset();
        steps(train);
        steps(twin_train);
        CHECK(Same(*core, Copy(*twin)) && !Same(*core, start), "Reset clears the running averages");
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
    const size_t count = core->Weights().size(), shared = core->Shared().size();
    CHECK(count == 128 * 7 * 2 * 4 && shared == (7 + 1) * 2 * 4,
          "dim 7, lookback 2, 4 depths: 7,168 weights and 64 shared numbers");

    Snapshot ramp;
    for (size_t i = 0; i < count; ++i)
        ramp.weights.push_back(static_cast<int16_t>(static_cast<int>(i * 9) % 65535 - 32767));
    for (size_t j = 0; j < shared; ++j)
        ramp.shared.push_back(static_cast<float>(j + 1) / static_cast<float>(shared));
    core->LoadWeights(ramp.weights, ramp.shared);
    CHECK(Same(*core, ramp), "LoadWeights then Weights and Shared return the same values");

    const auto other = Core::Create(Small(1));
    other->LoadWeights(core->Weights(), core->Shared());
    const std::vector<float> x(kSmallN, 0.5f);
    core->Forward(x);
    other->Forward(x);
    CHECK(core->Output() == other->Output(), "two Cores with the same weights give the same output");

    const std::span<const int16_t> w = ramp.weights;
    const std::span<const float> s = ramp.shared;
    CHECK(Throws([&] { core->LoadWeights(w.first(count - 1), s); }), "too few weights should throw");
    CHECK(Throws([&] { core->LoadWeights(w, s.first(shared - 1)); }),
          "too few shared numbers should throw");
    CHECK(Same(*core, ramp), "a rejected load leaves the network unchanged");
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
