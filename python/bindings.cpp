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
#include <string>

#include "../Core.h"
#include "../Training.h"

namespace py = pybind11;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {

py::array_t<float> vector_to_array(const std::vector<float>& v)
{
    py::array_t<float> arr(v.size());
    if (!v.empty())
        std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
    return arr;
}

} // namespace

// Single de-templated binding. Hypercube dim is a runtime constructor
// argument, so one C++ type and one Python class serve every dimension.
PYBIND11_MODULE(_core, m)
{
    m.doc() = "HypercubeLCN: a locally connected network on a Boolean "
              "hypercube, every weight trained";
#ifndef HYPERCUBE_LCN_VERSION
#  error "HYPERCUBE_LCN_VERSION must be set by CMake from hypercube_lcn/_version.py"
#endif
    m.attr("__version__") = HYPERCUBE_LCN_VERSION;

    py::enum_<EmbeddingMode>(m, "EmbeddingMode")
        .value("none", EmbeddingMode::None)
        .value("axis_gray", EmbeddingMode::AxisGray)
        .value("hilbert_gray", EmbeddingMode::HilbertGray);

    py::class_<Core>(m, "_Core")
        .def(py::init([](size_t dim, uint64_t seed, size_t z_max,
                         size_t gather_span, bool tanh_last,
                         py::object shape, EmbeddingMode embed) {
            CoreConfig cfg;
            cfg.dim         = dim;
            cfg.seed        = seed;
            cfg.z_max       = z_max;
            cfg.gather_span = gather_span;
            cfg.tanh_last   = tanh_last;
            cfg.embed       = embed;
            if (!shape.is_none())
            {
                for (py::handle axis : shape.cast<py::sequence>())
                    cfg.shape.push_back(axis.cast<size_t>());
            }
            return Core::Create(cfg);
        }),
            py::arg("dim"),
            py::arg("seed")        = 934791766227647176ULL,
            py::arg("z_max")       = 0ULL,
            py::arg("gather_span") = 2ULL,
            py::arg("tanh_last")   = false,
            py::arg("shape")       = py::none(),
            py::arg("embed")       = EmbeddingMode::AxisGray)

        .def("forward", [](Core& self, FloatArray x) {
            auto buf = x.request();
            if (static_cast<size_t>(buf.size) != self.N())
                throw std::invalid_argument(
                    "field size (" + std::to_string(buf.size)
                    + ") must equal N (" + std::to_string(self.N()) + ")");
            py::gil_scoped_release release;
            self.Forward(static_cast<const float*>(buf.ptr));
        }, py::arg("x"),
           "Run the forward pass on one length-N row-major grid. The "
           "embedding writes it onto vertices; None leaves the order "
           "unchanged. output() is vertex order.")

        .def("output", [](const Core& self) {
            return vector_to_array(self.Output());
        }, "Output field (length N) of the most recent forward(), in vertex "
           "order.")

        .def("output_grid", [](const Core& self) {
            const std::vector<float>& out = self.Output();
            const std::span<const uint32_t> idx = self.GridIndexOfVertex();
            if (idx.empty())
                return vector_to_array(out);
            py::array_t<float> arr(out.size());
            float* g = arr.mutable_data();
            for (size_t v = 0; v < out.size(); ++v)
                g[idx[v]] = out[v];
            return arr;
        }, "Output field (length N) of the most recent forward(), in grid "
           "order: the embedding undone.")

        .def("grid_index_of_vertex", [](const Core& self) {
            const std::span<const uint32_t> idx = self.GridIndexOfVertex();
            const size_t n = self.N();
            py::array_t<int64_t> arr(n);
            int64_t* a = arr.mutable_data();
            for (size_t v = 0; v < n; ++v)
                a[v] = idx.empty() ? static_cast<int64_t>(v)
                                   : static_cast<int64_t>(idx[v]);
            return arr;
        }, "Entry v is the grid index held by vertex v (identity for none).")

        .def("weights", [](const Core& self) {
            return vector_to_array(self.Weights());
        }, "Copy of all trainable weights: depth, axis, tap, vertex.")

        .def("load_weights", [](Core& self, FloatArray w) {
            auto buf = w.request();
            self.LoadWeights(static_cast<const float*>(buf.ptr),
                             static_cast<size_t>(buf.size));
        }, py::arg("weights"),
           "Replace all weights; length must equal len(weights()). "
           "Invalidates any loss not yet consumed by backward().")

        .def_property_readonly("dim", &Core::Dim)
        .def_property_readonly("N", &Core::N)
        .def_property_readonly("seed", &Core::Seed)
        .def_property_readonly("z_max", &Core::ZMax)
        .def_property_readonly("gather_span", &Core::GatherSpan)
        .def_property_readonly("tanh_last", &Core::TanhLast)
        .def_property_readonly("shape", [](const Core& self) {
            const std::vector<size_t>& axes = self.Config().shape;
            py::tuple out(axes.size());
            for (size_t i = 0; i < axes.size(); ++i)
                out[i] = axes[i];
            return out;
        })
        .def_property_readonly("embed", [](const Core& self) {
            return self.Config().embed;
        })
        .def_property_readonly("num_weights", [](const Core& self) {
            return self.Weights().size();
        });

    // keep_alive<1, 2>: the Training instance pins its Core — the C++ side
    // holds a bare reference, so the Core must outlive the Training.
    py::class_<Training>(m, "_Training")
        .def(py::init([](Core& core, float lr, float lr_min_frac,
                         int lr_decay_epochs, bool restore_best,
                         float beta1, float beta2, float eps) {
            TrainingConfig cfg;
            cfg.lr              = lr;
            cfg.lr_min_frac     = lr_min_frac;
            cfg.lr_decay_epochs = lr_decay_epochs;
            cfg.restore_best    = restore_best;
            cfg.beta1           = beta1;
            cfg.beta2           = beta2;
            cfg.eps             = eps;
            return std::make_unique<Training>(core, cfg);
        }),
            py::arg("core"),
            py::arg("lr")              = 5e-3f,
            py::arg("lr_min_frac")     = 1.0f,
            py::arg("lr_decay_epochs") = 0,
            py::arg("restore_best")    = false,
            py::arg("beta1")           = 0.9f,
            py::arg("beta2")           = 0.999f,
            py::arg("eps")             = 1e-8f,
            py::keep_alive<1, 2>())

        .def("loss", [](Training& self, FloatArray target) {
            auto buf = target.request();
            py::gil_scoped_release release;
            return self.Loss(std::span<const float>{
                static_cast<const float*>(buf.ptr),
                static_cast<size_t>(buf.size)});
        }, py::arg("target"),
           "0.5 * SSE against the most recent forward(), and the gradient "
           "seed for backward(). len(target) == N is the full grid and is "
           "embedded with the core's map. Shorter covers grid indices "
           "0..len-1 only; the rest of the cube is free hidden units.")

        .def("backward", [](Training& self) {
            py::gil_scoped_release release;
            self.Backward();
        }, "Backprop the most recent loss(), accumulating into the gradient. "
           "Consumes the loss seed: each loss() feeds exactly one backward().")

        .def("zero_grad", &Training::ZeroGrad,
             "Clear the accumulated gradient. Call at the start of each batch.")

        .def("adam", [](Training& self) {
            py::gil_scoped_release release;
            self.Adam();
        }, "One Adam step on the accumulated gradient. Does not clear the "
           "gradient; invalidates any loss not yet consumed by backward().")

        .def("set_epoch", &Training::SetEpoch,
             py::arg("epoch"), py::arg("num_epochs") = 0,
             "Set lr for this epoch from the cosine schedule. Horizon is "
             "lr_decay_epochs when > 0, else num_epochs. Call once at the "
             "start of the epoch.")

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
             "restore_best is off or there is none). Adam state is not "
             "rewound.")

        .def("reset", &Training::Reset,
             "Forget the gradient, Adam moments, step count, lr, and the "
             "best snapshot. Core weights are untouched.")

        .def("grad", [](const Training& self) {
            return vector_to_array(self.Grad());
        }, "Copy of the accumulated gradient, same layout as weights().")

        .def("accumulate_grad", [](Training& self, FloatArray g) {
            auto buf = g.request();
            py::gil_scoped_release release;
            self.AccumulateGrad(std::span<const float>{
                static_cast<const float*>(buf.ptr),
                static_cast<size_t>(buf.size)});
        }, py::arg("grad"),
           "Add an externally accumulated gradient (e.g. a worker's grad()) "
           "into this instance's gradient, elementwise. The data-parallel "
           "merge; length must equal len(grad()).")

        .def_property_readonly("lr", &Training::Lr)
        .def_property_readonly("has_best", &Training::HasBest)
        .def_property_readonly("best_epoch", &Training::BestEpoch)
        .def_property_readonly("best_metric", &Training::BestMetric)
        .def_property_readonly("restore_best_enabled", [](const Training& self) {
            return self.Config().restore_best;
        });
}
