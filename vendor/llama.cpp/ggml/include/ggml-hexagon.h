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
// Why fewer NPU sessions are in use than were configured (a session failed to open or did not answer in time), "" when all opened.
GGML_BACKEND_API const char * ggml_backend_hexagon_devices_note(void);
// HMX mode of the last Hexagon session started: "off" (HVX only), "fp16", or "w8a8" (8-bit integer HMX, on
// SoCs whose HMX has no FP16 mode).
GGML_BACKEND_API const char * ggml_backend_hexagon_hmx_mode(void);
// Whether the last Hexagon session's DSP library (skel) carries the fp32 HVX q8 activation scale, as the skel itself
// reports it (HTP_CAP_HVX_Q8_SCALE_F32). False for a skel built before it, whatever this host library is.
GGML_BACKEND_API bool ggml_backend_hexagon_hvx_q8_scale_f32(void);

#ifdef  __cplusplus
}
#endif
