#pragma once
#include "llama-context.h"
#include "ggml-backend-impl.h"

// The chip fails every piece of work while this lives, as Metal does after a failed command buffer.
struct ChipFailure {
    ggml_backend_t backend;
    decltype(ggml_backend_i::graph_compute) works;

    explicit ChipFailure(llama_context * ctx) {
        ggml_backend_sched_t sched = ctx->get_sched();
        backend = ggml_backend_sched_get_backend(sched, ggml_backend_sched_get_n_backends(sched) - 1);
        works = backend->iface.graph_compute;
        backend->iface.graph_compute = [](ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_FAILED; };
    }
    ~ChipFailure() { backend->iface.graph_compute = works; }
};
