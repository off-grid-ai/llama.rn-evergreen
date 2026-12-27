#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

// What the NPU runs without on this phone and why ("" when nothing): set once the backend has started.
GGML_BACKEND_API const char * ggml_backend_hexagon_note(void);
// HMX mode of the last Hexagon session started: "off" (HVX only), "fp16", or "w8a8" (8-bit integer HMX, on
// SoCs whose HMX has no FP16 mode).
GGML_BACKEND_API const char * ggml_backend_hexagon_hmx_mode(void);

#ifdef  __cplusplus
}
#endif
