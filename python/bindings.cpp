// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak
//
// Thin pybind11 surface for HypercubeLCN. Ergonomics (shape checks, fit,
// pickle, docs) live in hypercube_lcn/__init__.py.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>

// Found through the include path CMakeLists.txt sets: the repository root
// in a clone, core/ in the source package.
#include "Core.h"
#include "Training.h"

namespace py = pybind11;
using lcn::Core;
using lcn::CoreConfig;
using lcn::Training;
using lcn::TrainingConfig;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using WeightArray = py::array_t<int16_t, py::array::c_style>;

namespace {

template <class T, int Flags>
std::span<const T> view(const py::array_t<T, Flags>& a)
{
    return {a.data(), static_cast<size_t>(a.size())};
}

template <class T>
py::array_t<T> to_array(std::span<const T> v)
{
    py::array_t<T> arr(static_cast<py::ssize_t>(v.size()));
    if (!v.empty())
        std::memcpy(arr.mutable_data(), v.data(), v.size_bytes());
    return arr;
}

} // namespace

// Single de-templated binding. Hypercube dim is a runtime constructor
// argument, so one C++ type and one Python class serve every dimension.
PYBIND11_MODULE(_core, m)
{
    m.doc() = "HypercubeLCN: a locally connected network on a Boolean "
              "hypercube, with trained weights";
#ifndef HYPERCUBE_LCN_VERSION
#  error "HYPERCUBE_LCN_VERSION must be set by CMake from hypercube_lcn/_version.py"
#endif
    m.attr("__version__") = HYPERCUBE_LCN_VERSION;

    py::class_<Core>(m, "_Core")
        .def(py::init([](size_t dim, uint64_t seed, size_t z_max,
                         size_t gather_span, size_t threads) {
            CoreConfig cfg;
            cfg.dim         = dim;
            cfg.seed        = seed;
            cfg.z_max       = z_max;
            cfg.gather_span = gather_span;
            cfg.threads     = threads;
            return Core::Create(cfg);
        }),
            py::arg("dim"),
            py::arg("seed")        = 934791766227647176ULL,
            py::arg("z_max")       = 0ULL,
            py::arg("gather_span") = 3ULL,
            py::arg("threads")     = 1ULL)

        .def("forward", [](Core& self, FloatArray inputs) {
            const auto in = view(inputs);
            py::array_t<float> outputs(inputs.size());
            const std::span<float> out{outputs.mutable_data(), in.size()};
            {
                py::gil_scoped_release release;
                self.Forward(in, out);
            }
            return outputs;
        }, py::arg("inputs"),
           "Run the forward pass on one or more length-N fields, given one "
           "after another, and return the output fields the same way. Entry "
           "v of a field is vertex v. Every value must be in [-1, 1]; this "
           "is not checked.")

        .def("weights", [](const Core& self) {
            return to_array(self.Weights());
        }, "Copy of the neighbor weights as stored, int16 (depth, axis, tap, "
           "vertex). A weight is its tap's scale * stored / 32768.")

        .def("shared", [](const Core& self) {
            return to_array(self.Shared());
        }, "Copy of the numbers all vertices share: the scales (depth, axis, "
           "tap), then the self-tap numbers (depth, tap).")

        .def("load_weights", [](Core& self, WeightArray w, FloatArray shared) {
            self.LoadWeights(view(w), view(shared));
        }, py::arg("weights"), py::arg("shared"),
           "Replace the whole network by another one's weights() and "
           "shared(). Both lengths must match.")

        .def_property_readonly("dim", &Core::Dim)
        .def_property_readonly("N", &Core::N)
        .def_property_readonly("seed", &Core::Seed)
        .def_property_readonly("z_max", &Core::ZMax)
        .def_property_readonly("gather_span", &Core::GatherSpan)
        .def_property_readonly("threads", &Core::Threads)
        .def_property_readonly("num_weights", [](const Core& self) {
            return self.Weights().size();
        })
        .def_property_readonly("num_shared", [](const Core& self) {
            return self.Shared().size();
        });

    // keep_alive<1, 2>: the Training instance pins its Core — the C++ side
    // holds a bare reference, so the Core must outlive the Training.
    py::class_<Training>(m, "_Training")
        .def(py::init([](Core& core, float lr, float lr_min_frac,
                         int lr_decay_epochs, bool restore_best) {
            TrainingConfig cfg;
            cfg.lr              = lr;
            cfg.lr_min_frac     = lr_min_frac;
            cfg.lr_decay_epochs = lr_decay_epochs;
            cfg.restore_best    = restore_best;
            return std::make_unique<Training>(core, cfg);
        }),
            py::arg("core"),
            py::arg("lr")              = 1e-2f,
            py::arg("lr_min_frac")     = 1.0f,
            py::arg("lr_decay_epochs") = 0,
            py::arg("restore_best")    = false,
            py::keep_alive<1, 2>())

        .def("step", [](Training& self, FloatArray inputs, FloatArray targets) {
            const auto x = view(inputs);
            const auto y = view(targets);
            py::gil_scoped_release release;
            return self.Step(x, y);
        }, py::arg("inputs"), py::arg("targets"),
           "Train on one batch: forward, loss, gradient and one step. "
           "Inputs are length-N fields one after another; targets are as "
           "many targets of 1 .. N values, one after another. A target "
           "shorter than N covers vertices 0..len-1 only. Returns half the "
           "sum of squared errors over the batch, taken before the step.")

        .def("gradient", [](Training& self, FloatArray inputs,
                            FloatArray targets, size_t length) {
            const auto x = view(inputs);
            const auto y = view(targets);
            py::array_t<float> grad(static_cast<py::ssize_t>(length));
            const std::span<float> g{grad.mutable_data(), length};
            float loss = 0.f;
            {
                py::gil_scoped_release release;
                loss = self.Gradient(x, y, g);
            }
            return py::make_tuple(loss, grad);
        }, py::arg("inputs"), py::arg("targets"), py::arg("length"),
           "The loss and gradient step() would use for this batch, as "
           "(loss, grad). grad holds one value per neighbor weight, then one "
           "per shared number; length is their total. Changes nothing.")

        .def("set_epoch", &Training::SetEpoch,
             py::arg("epoch"), py::arg("num_epochs") = 0,
             "Set lr for this epoch from the cosine schedule. The decay "
             "length is lr_decay_epochs when > 0, else num_epochs. Call "
             "once at the start of the epoch.")

        .def("observe", [](Training& self, float metric, int epoch) {
            // A new best copies the full weight vector — release the GIL
            // like the other weight-sized operations.
            py::gil_scoped_release release;
            self.Observe(metric, epoch);
        }, py::arg("metric"), py::arg("epoch"),
           "Snapshot weights on a strict new low metric; non-finite metrics "
           "are ignored. No-op unless restore_best is on.")

        .def("restore_best", &Training::RestoreBest,
             "Write the best-metric snapshot back into the core (no-op if "
             "restore_best is off or there is none). The running averages "
             "are not rewound.")

        .def("reset", &Training::Reset,
             "Clear the running averages, step count and the best snapshot, and "
             "set lr back to its start. Core weights are untouched.")

        .def_property_readonly("lr", &Training::Lr)
        .def_property_readonly("has_best", &Training::HasBest)
        .def_property_readonly("best_epoch", &Training::BestEpoch)
        .def_property_readonly("best_metric", &Training::BestMetric)
        .def_property_readonly("restore_best_enabled", [](const Training& self) {
            return self.Config().restore_best;
        });
}
